-- Apply after migration on the dedicated hosted project, as project database owner.
create extension if not exists pg_cron;
select cron.schedule('laterbox-observability-hourly','*/5 * * * *','select public.laterbox_rollup()');
insert into storage.buckets(id,name,public)
values ('laterbox-telemetry-archive','laterbox-telemetry-archive',false)
on conflict (id) do nothing;
