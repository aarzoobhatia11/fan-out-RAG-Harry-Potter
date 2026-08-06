-- Harry Potter RAG — Supabase (Postgres + pgvector) schema.
-- One database, two paradigms: vector store (chunks) + graph store
-- (characters, relationships). Apply with: supabase db push, or paste into
-- the SQL editor. Kept in sync with the applied migration.

create extension if not exists vector;

-- ============ VECTOR STORE: chunks ============
create table if not exists chunks (
  chunk_id            text primary key,
  parent_id           text not null,
  is_parent           boolean not null default false,
  book                int  not null,
  chapter_in_book     int  not null,
  global_chapter_idx  int  not null,
  chapter_title       text not null,
  start_page          int  not null,
  text                text not null,
  n_tokens            int  not null,
  characters_present  text[] not null default '{}',
  embedding           vector(768),   -- null for parent chunks (not embedded)
  fts tsvector generated always as (to_tsvector('english', text)) stored
);

create index if not exists chunks_embedding_idx on chunks using hnsw (embedding vector_cosine_ops);
create index if not exists chunks_fts_idx        on chunks using gin (fts);
create index if not exists chunks_chapter_idx    on chunks (global_chapter_idx);
create index if not exists chunks_book_idx       on chunks (book);
create index if not exists chunks_parent_idx     on chunks (parent_id);

-- ============ GRAPH STORE: characters + relationships ============
create table if not exists characters (
  name                     text primary key,
  role                     text,
  first_appearance_chapter int,
  bio                      text
);

create table if not exists relationships (
  id                bigint generated always as identity primary key,
  source            text not null,
  target            text not null,
  type              text not null,
  sentiment         real,
  first_seen_chapter int,
  evidence          text,
  citation          text
);
create index if not exists relationships_source_idx on relationships (source);
create index if not exists relationships_target_idx on relationships (target);

-- ============ SEARCH FUNCTIONS ============
-- Dense (vector) search with spoiler ceiling + optional per-book filter.
create or replace function match_chunks (
  query_embedding vector(768),
  match_count int default 8,
  max_chapter int default 999,
  book_filter int default null
) returns table (
  chunk_id text, parent_id text, book int, chapter_in_book int,
  global_chapter_idx int, chapter_title text, start_page int,
  text text, characters_present text[], similarity float
) language sql stable as $$
  select c.chunk_id, c.parent_id, c.book, c.chapter_in_book,
         c.global_chapter_idx, c.chapter_title, c.start_page,
         c.text, c.characters_present,
         1 - (c.embedding <=> query_embedding) as similarity
  from chunks c
  where c.is_parent = false
    and c.embedding is not null
    and c.global_chapter_idx <= max_chapter
    and (book_filter is null or c.book = book_filter)
  order by c.embedding <=> query_embedding
  limit match_count;
$$;

-- Lexical (keyword) search over the same rows, same filters.
create or replace function keyword_chunks (
  query_text text,
  match_count int default 8,
  max_chapter int default 999,
  book_filter int default null
) returns table (
  chunk_id text, parent_id text, book int, chapter_in_book int,
  global_chapter_idx int, chapter_title text, start_page int,
  text text, characters_present text[], rank float
) language sql stable as $$
  select c.chunk_id, c.parent_id, c.book, c.chapter_in_book,
         c.global_chapter_idx, c.chapter_title, c.start_page,
         c.text, c.characters_present,
         ts_rank(c.fts, websearch_to_tsquery('english', query_text)) as rank
  from chunks c
  where c.is_parent = false
    and c.global_chapter_idx <= max_chapter
    and (book_filter is null or c.book = book_filter)
    and c.fts @@ websearch_to_tsquery('english', query_text)
  order by rank desc
  limit match_count;
$$;
