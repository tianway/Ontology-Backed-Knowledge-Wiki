CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public;
CREATE TABLE IF NOT EXISTS libraries (
 id text primary key, name text not null, revision bigint default 0, draft jsonb not null,
 active text, epoch bigint default 0, state text default 'uninitialized'
);
CREATE TABLE IF NOT EXISTS members (
 kb text references libraries, actor text, role text not null check(role in ('owner','editor','reviewer','reader')),
 primary key(kb,actor)
);
CREATE TABLE IF NOT EXISTS revisions (
 kb text references libraries, revision bigint, actor text not null, action text not null,
 draft jsonb not null, created timestamptz default now(), primary key(kb,revision)
);
CREATE TABLE IF NOT EXISTS ontology_versions (
 kb text references libraries, version text, schema jsonb not null, revision bigint not null,
 actor text not null, created timestamptz default now(), primary key(kb,version)
);
CREATE TABLE IF NOT EXISTS ontology_candidates (
 kb text references libraries, id text, schema jsonb not null, source_ids jsonb not null,
 status text not null default 'pending' check(status in ('pending','accepted','rejected')),
 actor text not null, created timestamptz default now(), decided_by text, decided_at timestamptz,
 primary key(kb,id)
);
CREATE TABLE IF NOT EXISTS jobs (
 kb text references libraries, id text, actor text not null, manifest jsonb not null, epoch bigint not null,
 request_key text not null, state text default 'queued', attempts int default 0, lease text, expires timestamptz,
 error text, created timestamptz default now(), primary key(kb,id), unique(kb,request_key)
);
ALTER TABLE jobs ADD COLUMN IF NOT EXISTS kind text NOT NULL DEFAULT 'publish';
ALTER TABLE jobs ADD COLUMN IF NOT EXISTS progress integer NOT NULL DEFAULT 0 CHECK(progress BETWEEN 0 AND 100);
ALTER TABLE jobs ADD COLUMN IF NOT EXISTS result jsonb;
CREATE INDEX IF NOT EXISTS jobs_ready ON jobs(created,id) WHERE state IN ('queued','building');
CREATE INDEX IF NOT EXISTS jobs_by_kb ON jobs(kb,created);
CREATE TABLE IF NOT EXISTS releases (
 kb text, version text, manifest jsonb not null, digest text not null, created timestamptz default now(),
 foreign key(kb,version) references jobs(kb,id), primary key(kb,version)
);
CREATE TABLE IF NOT EXISTS artifacts (
 kb text, version text, digest text not null, primary key(kb,version),
 foreign key(kb,version) references releases
);
CREATE TABLE IF NOT EXISTS entities (
 kb text, version text, id text, data jsonb not null, primary key(kb,version,id),
 foreign key(kb,version) references releases
);
CREATE TABLE IF NOT EXISTS relations (
 kb text, version text, source text, target text, kind text, data jsonb not null,
 primary key(kb,version,source,target,kind), foreign key(kb,version,source) references entities,
 foreign key(kb,version,target) references entities
);
CREATE INDEX IF NOT EXISTS inbound ON relations(kb,version,target);
CREATE TABLE IF NOT EXISTS chunks (
 kb text, version text, id text, evidence jsonb not null, terms tsvector not null, embedding vector,
 primary key(kb,version,id), foreign key(kb,version) references releases
);
CREATE INDEX IF NOT EXISTS fulltext ON chunks USING gin(terms);
CREATE OR REPLACE FUNCTION releases_immutable_guard() RETURNS trigger AS $$
BEGIN
  IF TG_OP = 'DELETE' AND current_setting('okw.deleting_kb', true) = OLD.kb THEN
    RETURN OLD;
  END IF;
  RAISE EXCEPTION 'published versions are immutable';
END;
$$ LANGUAGE plpgsql;
DROP TRIGGER IF EXISTS releases_immutable ON releases;
CREATE TRIGGER releases_immutable BEFORE UPDATE OR DELETE ON releases
FOR EACH ROW EXECUTE FUNCTION releases_immutable_guard();
