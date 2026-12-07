-- Dedicated telemetry project only. No Firebase data or public client access.
create table public.laterbox_traces (
  trace_id uuid primary key,
  received_at timestamptz not null default now(),
  started_at timestamptz not null,
  runtime text not null check (runtime in ('python','vercel','cloudflare')),
  route text not null check (length(route) <= 200),
  deployment text not null,
  rolled_up boolean not null default false,
  payload jsonb not null check (jsonb_typeof(payload) = 'object')
);
create index laterbox_traces_started_idx on public.laterbox_traces(started_at);
create index laterbox_traces_pending_idx on public.laterbox_traces(received_at) where not rolled_up;
create index laterbox_traces_received_idx on public.laterbox_traces(received_at, trace_id);
create table public.laterbox_trace_receipts (
  trace_id uuid primary key,
  received_at timestamptz not null default now()
);
create table public.laterbox_hourly (
  bucket timestamptz not null,
  runtime text not null,
  route text not null,
  deployment text not null,
  requests bigint not null,
  error_count bigint not null,
  measured_cpu_ns numeric not null,
  wall_ns numeric not null,
  dropped_spans bigint not null,
  primary key (bucket, runtime, route, deployment)
);
create table public.laterbox_stage_hourly (
  bucket timestamptz not null,
  runtime text not null,
  route text not null,
  deployment text not null,
  stage text not null,
  calls bigint not null,
  measured_cpu_ns numeric not null,
  wall_ns numeric not null,
  primary key (bucket,runtime,route,deployment,stage)
);
create table public.laterbox_archive_manifest (
  object_path text primary key,
  sha256 text not null check (sha256 ~ '^[0-9a-f]{64}$'),
  record_count integer not null check (record_count > 0),
  archived_at timestamptz not null default now()
);
alter table public.laterbox_traces enable row level security;
alter table public.laterbox_trace_receipts enable row level security;
alter table public.laterbox_hourly enable row level security;
alter table public.laterbox_stage_hourly enable row level security;
alter table public.laterbox_archive_manifest enable row level security;
revoke all on public.laterbox_trace_receipts,public.laterbox_traces,public.laterbox_hourly,public.laterbox_stage_hourly,public.laterbox_archive_manifest from public,anon,authenticated;
grant select,insert on public.laterbox_trace_receipts to service_role;
grant select,insert,delete on public.laterbox_traces to service_role;
grant update (rolled_up) on public.laterbox_traces to service_role;
grant select,insert,update,delete on public.laterbox_hourly,public.laterbox_stage_hourly to service_role;
grant select,insert on public.laterbox_archive_manifest to service_role;

-- Idempotent, transactional ingestion. Ack counts accepted or previously inserted IDs.
create function public.laterbox_ingest_traces(records jsonb) returns integer
language plpgsql security invoker set search_path = '' as $$
declare r jsonb;
begin
  if jsonb_typeof(records) is distinct from 'array' or jsonb_array_length(records) not between 1 and 100 then
    raise exception 'invalid telemetry batch';
  end if;
  for r in select value from jsonb_array_elements(records) loop
    if (r->>'schema_version') is distinct from '1'
       or jsonb_typeof(r->'spans') is distinct from 'array'
       or jsonb_array_length(r->'spans') > 4096
       or jsonb_typeof(r->'firestore_operations') is distinct from 'array'
       or jsonb_array_length(r->'firestore_operations') > 1024
       or (r ? 'events' and (jsonb_typeof(r->'events') is distinct from 'array' or jsonb_array_length(r->'events') > 1024))
       or pg_column_size(r) > 2097152 then
      raise exception 'invalid telemetry record';
    end if;
    insert into public.laterbox_trace_receipts(trace_id) values ((r->>'trace_id')::uuid) on conflict do nothing;
    if not found then continue; end if;
    insert into public.laterbox_traces(trace_id,started_at,runtime,route,deployment,payload)
    values ((r->>'trace_id')::uuid,(r->>'started_at')::timestamptz,
            r->>'runtime',r->>'route',coalesce(r->>'deployment','unknown'),r)
    on conflict (trace_id) do nothing;
  end loop;
  return jsonb_array_length(records);
end $$;

create function public.laterbox_telemetry_summary(hours integer default 24) returns jsonb
language sql stable security invoker set search_path = '' as $$
with traces as (
 select * from public.laterbox_traces
 where started_at >= now() - make_interval(hours => greatest(1,least(hours,168)))
), routes as (
 select runtime,route,deployment,count(*) requests,
 count(*) filter (where (payload->>'status')::integer >= 500 or payload->>'error' is not null) errors,
 sum(coalesce((payload->>'measured_exclusive_cpu_ns')::numeric,0)) / 1000000 measured_cpu_ms,
 percentile_cont(0.5) within group (order by (payload->>'wall_ns')::double precision) / 1000000 p50_wall_ms,
 percentile_cont(0.95) within group (order by (payload->>'wall_ns')::double precision) / 1000000 p95_wall_ms,
 percentile_cont(0.99) within group (order by (payload->>'wall_ns')::double precision) / 1000000 p99_wall_ms,
 sum(coalesce((payload->>'dropped_spans')::bigint,0)) dropped_spans,
 sum(coalesce((payload->>'dropped_operations')::bigint,0)) dropped_operations
 from traces group by runtime,route,deployment
), stages as (
 select runtime,route,deployment,s->>'stage' stage,count(*) calls,
 sum((s->>'exclusive_cpu_ns')::numeric) / 1000000 measured_cpu_ms,
 sum((s->>'wall_ns')::numeric) / 1000000 inclusive_wall_ms,
 percentile_cont(0.5) within group(order by (s->>'cpu_ns')::double precision) / 1000000 p50_inclusive_cpu_ms,
 percentile_cont(0.95) within group(order by (s->>'cpu_ns')::double precision) / 1000000 p95_inclusive_cpu_ms,
 percentile_cont(0.99) within group(order by (s->>'cpu_ns')::double precision) / 1000000 p99_inclusive_cpu_ms
 from traces cross join lateral jsonb_array_elements(payload->'spans') s
 group by runtime,route,deployment,s->>'stage'
), ops as (
 select runtime,route,o->>'repository' repository,o->>'collection' collection,
 o->>'op' operation,o->>'cache' cache_status,sum((o->>'count')::bigint) operation_count
 from traces cross join lateral jsonb_array_elements(payload->'firestore_operations') o
 group by runtime,route,o->>'repository',o->>'collection',o->>'op',o->>'cache'
)
select jsonb_build_object(
 'requests',(select count(*) from traces),
 'routes',coalesce((select jsonb_agg(to_jsonb(routes) order by measured_cpu_ms desc) from routes),'[]'::jsonb),
 'stages',coalesce((select jsonb_agg(to_jsonb(stages) order by measured_cpu_ms desc nulls last) from stages),'[]'::jsonb),
 'firestore',coalesce((select jsonb_agg(to_jsonb(ops) order by operation_count desc) from ops),'[]'::jsonb)
)
$$;

-- Transactional additive rollups; each raw row is accounted for exactly once.
-- Process bounded batches; late arrivals are attributed to their original hour.
create function public.laterbox_rollup() returns integer
language plpgsql security invoker set search_path = '' as $$
declare ids uuid[];
begin
 select array_agg(trace_id) into ids from (
   select trace_id from public.laterbox_traces where not rolled_up
   order by received_at limit 5000 for update skip locked
 ) pending;
 delete from public.laterbox_hourly where bucket < now()-interval '180 days';
 delete from public.laterbox_stage_hourly where bucket < now()-interval '180 days';
 if ids is null then return 0; end if;
 insert into public.laterbox_hourly
 select date_trunc('hour',started_at,'UTC'),runtime,route,deployment,count(*),
 count(*) filter (where (payload->>'status')::integer >= 500 or payload->>'error' is not null),
 sum(coalesce((payload->>'measured_exclusive_cpu_ns')::numeric,0)),
 sum(coalesce((payload->>'wall_ns')::numeric,0)),
 sum(coalesce((payload->>'dropped_spans')::bigint,0))
 from public.laterbox_traces where trace_id=any(ids) and started_at >= now()-interval '180 days'
 group by 1,2,3,4
 on conflict (bucket,runtime,route,deployment) do update set
 requests=public.laterbox_hourly.requests+excluded.requests,error_count=public.laterbox_hourly.error_count+excluded.error_count,
 measured_cpu_ns=public.laterbox_hourly.measured_cpu_ns+excluded.measured_cpu_ns,
 wall_ns=public.laterbox_hourly.wall_ns+excluded.wall_ns,dropped_spans=public.laterbox_hourly.dropped_spans+excluded.dropped_spans;
 insert into public.laterbox_stage_hourly
 select date_trunc('hour',started_at,'UTC'),runtime,route,deployment,s->>'stage',count(*),
 sum(coalesce((s->>'exclusive_cpu_ns')::numeric,0)),sum(coalesce((s->>'wall_ns')::numeric,0))
 from public.laterbox_traces cross join lateral jsonb_array_elements(payload->'spans') s
 where trace_id=any(ids) and started_at >= now()-interval '180 days' group by 1,2,3,4,5
 on conflict (bucket,runtime,route,deployment,stage) do update set
 calls=public.laterbox_stage_hourly.calls+excluded.calls,
 measured_cpu_ns=public.laterbox_stage_hourly.measured_cpu_ns+excluded.measured_cpu_ns,
 wall_ns=public.laterbox_stage_hourly.wall_ns+excluded.wall_ns;
 update public.laterbox_traces set rolled_up=true where trace_id=any(ids);
 return cardinality(ids);
end $$;

-- Archive client must verify the private Storage object before acknowledging these exact IDs.
-- Raw data is never deleted automatically by age alone.
create function public.laterbox_confirm_archive(object_path text, sha256 text, ids uuid[]) returns integer
language plpgsql security invoker set search_path = '' as $$
declare removed integer;
begin
 if cardinality(ids) not between 1 and 500 then raise exception 'invalid archive batch'; end if;
 insert into public.laterbox_archive_manifest values (object_path,sha256,cardinality(ids),now())
 on conflict do nothing;
 if not found then return 0; end if;
 delete from public.laterbox_traces where trace_id=any(ids)
 and rolled_up and received_at < now()-interval '7 days' and started_at < now()-interval '7 days';
 get diagnostics removed = row_count;
 if removed <> cardinality(ids) then raise exception 'archive rows changed or not eligible'; end if;
 return removed;
end $$;

revoke all on function public.laterbox_ingest_traces(jsonb),public.laterbox_telemetry_summary(integer),public.laterbox_rollup(),public.laterbox_confirm_archive(text,text,uuid[]) from public,anon,authenticated;
grant execute on function public.laterbox_ingest_traces(jsonb),public.laterbox_telemetry_summary(integer),public.laterbox_rollup(),public.laterbox_confirm_archive(text,text,uuid[]) to service_role;
