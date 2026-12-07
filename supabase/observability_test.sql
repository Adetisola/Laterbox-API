-- Run on an isolated local PostgreSQL database after the migration.
begin;
set local role service_role;
do $$
declare r jsonb := jsonb_build_object(
 'schema_version',1,'trace_id','00000000-0000-0000-0000-000000000001','runtime','vercel',
 'route','/home','deployment','test','started_at',now()-interval '9 days','status',200,
 'wall_ns',1000000,'measured_exclusive_cpu_ns',100000,'spans',jsonb_build_array(jsonb_build_object(
 'stage','catalogue.filter','cpu_ns',100000,'exclusive_cpu_ns',100000,'wall_ns',1000000)),
 'firestore_operations','[]'::jsonb);
begin
 if public.laterbox_ingest_traces(jsonb_build_array(r)) <> 1 then raise exception 'ack failed'; end if;
 if public.laterbox_ingest_traces(jsonb_build_array(r)) <> 1 then raise exception 'retry ack failed'; end if;
 if (select count(*) from public.laterbox_traces) <> 1 then raise exception 'duplicate row'; end if;
 if public.laterbox_rollup() <> 1 or public.laterbox_rollup() <> 0 then raise exception 'rollup duplicate'; end if;
 if (select sum(requests) from public.laterbox_hourly) <> 1 then raise exception 'rollup wrong'; end if;
 -- Backdate ingestion to make the test trace eligible without changing production privileges.
 if (public.laterbox_telemetry_summary(168)->>'requests')::int <> 0 then raise exception 'summary range wrong'; end if;
end $$;
reset role;
update public.laterbox_traces set received_at=now()-interval '9 days';
set local role service_role;
select public.laterbox_confirm_archive('test.jsonl.gz',repeat('a',64),array['00000000-0000-0000-0000-000000000001'::uuid]);
do $$
declare r jsonb := jsonb_build_object('schema_version',1,'trace_id','00000000-0000-0000-0000-000000000001',
 'runtime','vercel','route','/home','deployment','test','started_at',now()-interval '9 days',
 'spans','[]'::jsonb,'firestore_operations','[]'::jsonb);
begin
 perform public.laterbox_ingest_traces(jsonb_build_array(r));
 if exists(select 1 from public.laterbox_traces) then raise exception 'archive retry resurrected row'; end if;
end $$;
reset role;
set local role anon;
do $$ begin
 if has_table_privilege(current_user,'public.laterbox_traces','select') then raise exception 'anon access'; end if;
 if has_function_privilege(current_user,'public.laterbox_ingest_traces(jsonb)','execute') then raise exception 'anon ingest'; end if;
end $$;
reset role;
set local role authenticated;
do $$ begin
 if has_table_privilege(current_user,'public.laterbox_traces','select') then raise exception 'authenticated access'; end if;
 if has_function_privilege(current_user,'public.laterbox_telemetry_summary(integer)','execute') then raise exception 'authenticated summary'; end if;
end $$;
rollback;
