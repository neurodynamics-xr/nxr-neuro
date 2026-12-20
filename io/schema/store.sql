-- THE OBJECT STORE (format 103). Four classes of object (manifold, field, selection, operator), each IMMUTABLE and identified by how it was made:
-- a made object's id is the hash of how it was made (the operator, the input objects by slot, the parameters, the code version) and its output
-- slot; an imported object's id is the hash of its source (path, size, modification time, importer version). Names are refs, apart from identity:
-- recomputing or re-importing moves a ref and never changes an object. The types of an object are rows (one type table a class, a factor table
-- for the domain of fields and selections, the two ends of an operator): every check is answered from rows, never by reading an array. Arrays are files
-- of the Zarr tree, described here (array); no array bytes are stored in this database. There is no status column and no trigger: an object
-- written is complete (one transaction writes the object, its inputs, its types and its arrays' rows, then moves the ref).
-- One store a package (a subject's or the template's `store.sqlite`); ids are global (hashes), so an object's inputs may be objects of another package.
-- Vocabularies are tables seeded here and read-only: every host reads them from one place.
PRAGMA user_version = 103;

CREATE TABLE meta (
  key   TEXT PRIMARY KEY,
  value TEXT NOT NULL
) STRICT;

-- ── vocabularies ───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
-- what can be done with two values of a coefficient group or space: a difference, a sum, an order, a scaling by a real number
CREATE TABLE value_structure (
  name           TEXT PRIMARY KEY,
  has_difference INTEGER NOT NULL CHECK (has_difference IN (0, 1)),
  has_sum        INTEGER NOT NULL CHECK (has_sum IN (0, 1)),
  has_order      INTEGER NOT NULL CHECK (has_order IN (0, 1)),
  has_scaling    INTEGER NOT NULL CHECK (has_scaling IN (0, 1)),
  meaning        TEXT NOT NULL
) STRICT;
INSERT INTO value_structure VALUES
  ('torsor',               1, 0, 0, 0, 'differences only: positions, times, phases read as points'),
  ('group',                1, 1, 0, 0, 'a group without order: U(1) phase, positive quantities under multiplication'),
  ('ordered_group',        1, 1, 1, 0, 'a group with an order: integers, counts'),
  ('vector_space',         1, 1, 0, 1, 'sums and scalings without order: vectors, complex values, currents'),
  ('ordered_vector_space', 1, 1, 1, 1, 'signed reals: curvature, amplitude, a scalar map');

CREATE TABLE number_system (
  name       TEXT PRIMARY KEY,
  components INTEGER NOT NULL CHECK (components IN (1, 2))   -- real numbers a value needs (complex: 2)
) STRICT;
INSERT INTO number_system VALUES ('boolean', 1), ('integer', 1), ('real', 1), ('complex', 2);

CREATE TABLE bundle (name TEXT PRIMARY KEY, meaning TEXT NOT NULL) STRICT;
INSERT INTO bundle VALUES
  ('trivial', 'one fixed fibre, named by a coordinate system'),
  ('tangent', 'a different plane at each point: comparing values at two points needs a connection');

CREATE TABLE tensor_symmetry (name TEXT PRIMARY KEY) STRICT;
INSERT INTO tensor_symmetry VALUES ('none'), ('symmetric'), ('antisymmetric');

CREATE TABLE object_class (name TEXT PRIMARY KEY) STRICT;
INSERT INTO object_class VALUES ('manifold'), ('field'), ('selection'), ('operator');

CREATE TABLE family (name TEXT PRIMARY KEY) STRICT;
INSERT INTO family VALUES ('basis'), ('composite'), ('differential'), ('draw'), ('duality'), ('endomorphism'), ('execution'), ('manifold-op'), ('map'),
  ('measure'), ('other'), ('pointwise'), ('representation'), ('select');

CREATE TABLE toolbox (
  name  TEXT PRIMARY KEY,
  layer INTEGER CHECK (layer IS NULL OR layer BETWEEN 0 AND 3)   -- 0 mathematics, 1 spaces, 2 domain compositions, 3 analyses; NULL execution
) STRICT;
INSERT INTO toolbox VALUES
  ('linear algebra', 0), ('signal processing', 0), ('statistics', 0),
  ('exterior calculus', 1), ('geometry', 1), ('grids and selections', 1), ('spectral geometry', 1),
  ('MEG and EEG', 2), ('anatomy', 2), ('source imaging', 2),
  ('analyses', 3), ('events', 3), ('fibres', 3), ('flow', 3), ('validations', 3),
  ('execution', NULL);

CREATE TABLE linearity (name TEXT PRIMARY KEY, meaning TEXT NOT NULL) STRICT;
INSERT INTO linearity VALUES
  ('linear',    'a contraction: composes with other linear operators before running'),
  ('pointwise', 'a function of the values, cell by cell'),
  ('general',   'any other operation on fields, as code');

CREATE TABLE layout (name TEXT PRIMARY KEY, meaning TEXT NOT NULL) STRICT;
INSERT INTO layout VALUES
  ('dense',      'one array, C order'),
  ('csr',        'compressed rows: data, indices, indptr'),
  ('csc',        'compressed columns: data, indices, indptr'),
  ('analytic',   'no bytes: evaluated from its parameters and inputs'),
  ('factored',   'several parts whose product is the value');

CREATE TABLE dtype (name TEXT PRIMARY KEY, bytes INTEGER NOT NULL) STRICT;
INSERT INTO dtype VALUES ('bool', 1), ('uint8', 1), ('int8', 1), ('uint16', 2), ('int16', 2), ('uint32', 4), ('int32', 4), ('uint64', 8), ('int64', 8),
  ('float16', 2), ('float32', 4), ('float64', 8), ('complex64', 8), ('complex128', 16);

-- ── scope: the dataset's subjects and acquisitions (the names refs are given in) ───────────────────────────────────────────────────────────────
CREATE TABLE subject (
  id   TEXT PRIMARY KEY,
  name TEXT NOT NULL UNIQUE,
  kind TEXT NOT NULL DEFAULT 'subject' CHECK (kind IN ('subject', 'template'))
) STRICT;

CREATE TABLE acquisition (
  id         TEXT PRIMARY KEY,
  subject_id TEXT NOT NULL REFERENCES subject (id),
  label      TEXT NOT NULL,
  entities   TEXT NOT NULL DEFAULT '{}',   -- JSON: the BIDS entities (session, task, run, ...)
  UNIQUE (subject_id, label)
) STRICT;

-- ── identity ────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
-- An object is imported (its source) or made: an operator applied to input objects by slot, with parameters, by a version of its code, and the
-- output of that operation it is. An operation that makes several outputs makes several objects, each carrying the same operator, parameters and
-- inputs and its own output. A library operator (an operations library row) is an import of the library.
CREATE TABLE object (
  id            TEXT PRIMARY KEY,
  class         TEXT NOT NULL REFERENCES object_class (name),
  operator_id   TEXT REFERENCES object (id) DEFERRABLE INITIALLY DEFERRED,   -- made: the operator it was made by
  parameters    TEXT,                         -- made: JSON, canonical
  code_version  TEXT,                         -- made: the version of the operator's code
  output        TEXT,                         -- made: the operation's output this object is
  import_source TEXT,                         -- imported: JSON: path, size, mtime_ns, importer and its version
  home          TEXT,                         -- NULL: this package holds its arrays; else the package (its subject id) that does. An object of another
                                              -- package (a template's surface, a subject's result the template averages) is a row here with its type
                                              -- rows copied: objects never change, so the copies never go stale
  created_utc   TEXT NOT NULL,
  CHECK ((operator_id IS NULL) <> (import_source IS NULL)),   -- made or imported, never both, never neither
  CHECK ((operator_id IS NULL) = (output IS NULL)),
  CHECK ((operator_id IS NULL) = (parameters IS NULL)),
  CHECK ((operator_id IS NULL) = (code_version IS NULL))
) STRICT;

-- a made object's inputs: the objects in each of its operator's slots, in order
CREATE TABLE input (
  object_id TEXT NOT NULL REFERENCES object (id),
  slot      TEXT NOT NULL,
  position  INTEGER NOT NULL DEFAULT 0,   -- a slot that takes several objects
  input_id  TEXT NOT NULL REFERENCES object (id) DEFERRABLE INITIALLY DEFERRED,
  PRIMARY KEY (object_id, slot, position)
) STRICT, WITHOUT ROWID;
CREATE INDEX input_of ON input (input_id);   -- what was made from an object

-- names: a ref in a scope (the dataset: subject_id ''; a subject; an acquisition of it) points at an object; moving a ref changes no object
CREATE TABLE ref (
  subject_id     TEXT NOT NULL DEFAULT '',
  acquisition_id TEXT NOT NULL DEFAULT '',
  name           TEXT NOT NULL,
  object_id      TEXT NOT NULL REFERENCES object (id),
  set_utc        TEXT NOT NULL,
  PRIMARY KEY (subject_id, acquisition_id, name)
) STRICT, WITHOUT ROWID;
CREATE INDEX ref_object ON ref (object_id);   -- the names an object has
CREATE INDEX ref_name ON ref (subject_id, name);   -- a name in a subject, whatever acquisition scopes it

-- TRANSITIONAL, removed with schema 56: the schema-56 row each kept object was mapped from (a product or an image manifold, which is no object, keeps
-- its factors), so that a writer keeps only the objects of the rows it wrote and resolves the rows they name here
CREATE TABLE from_56 (
  row_id    TEXT PRIMARY KEY,
  object_id TEXT REFERENCES object (id),
  factors   TEXT,                        -- JSON: the factors' object ids, for a product or an image
  CHECK ((object_id IS NULL) <> (factors IS NULL))
) WITHOUT ROWID;
-- TRANSITIONAL, removed with schema 56: the schema-56 row each name came from, so a deleted row, or a row mapped again that no longer gives a name,
-- takes its names away
CREATE TABLE from_56_name (
  subject_id     TEXT NOT NULL,
  acquisition_id TEXT NOT NULL,
  name           TEXT NOT NULL,
  row_id         TEXT NOT NULL,
  PRIMARY KEY (subject_id, acquisition_id, name)
) STRICT, WITHOUT ROWID;
CREATE INDEX from_56_name_row ON from_56_name (row_id);

-- ── types ───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
-- a manifold is a cell complex: its rank (its highest degree) and its cells (the boundaries are arrays: part 'boundary_<k>'); geometry is fields on it
CREATE TABLE manifold (
  object_id TEXT PRIMARY KEY REFERENCES object (id),
  rank      INTEGER NOT NULL CHECK (rank BETWEEN 0 AND 3)
) STRICT;
CREATE INDEX manifold_rank ON manifold (rank);

-- A MANIFOLD'S CELLS: how many it has of each degree k, primal (dual 0) and dual (dual 1: the dual of a k-cell is a (rank - k)-cell, so there are
-- n_(rank - k) of them). Every (manifold, degree, dual) a field, a selection or an operator names is a row here (a composite foreign key), so a
-- degree a manifold does not have is refused by the database.
CREATE TABLE cells (
  manifold_id TEXT NOT NULL REFERENCES object (id),
  degree      INTEGER NOT NULL CHECK (degree BETWEEN 0 AND 3),
  dual        INTEGER NOT NULL CHECK (dual IN (0, 1)),
  n           INTEGER NOT NULL CHECK (n >= 0),
  PRIMARY KEY (manifold_id, degree, dual)
) STRICT, WITHOUT ROWID;

-- A MANIFOLD'S HOMOLOGY: its Betti numbers, one row a rank k (0 .. the manifold's rank): b_k = n_k - rank(d_k) - rank(d_(k+1)) over the field with two elements, from the
-- boundary maps alone (exact; no orientation needed; it equals the rational Betti numbers when the homology has no 2-torsion). Derived from the cells, kept so that a
-- reader asks for them and nothing recomputes: rows only, written when the manifold is kept or made (a record's `betti`) or on request (keep_homology). A manifold
-- with no rows has not had them computed (the properties `betti` and `euler_characteristic` are then null). Rows go with the manifold (ON DELETE CASCADE).
-- IF NOT EXISTS: a store made before this table opens for writing and gains it (ObjectStore::open).
CREATE TABLE IF NOT EXISTS homology (
  manifold_id TEXT NOT NULL REFERENCES object (id) ON DELETE CASCADE,
  rank        INTEGER NOT NULL CHECK (rank BETWEEN 0 AND 3),
  betti       INTEGER NOT NULL CHECK (betti >= 0),
  PRIMARY KEY (manifold_id, rank)
) STRICT, WITHOUT ROWID;

-- AN OBJECT KEPT AS A RECIPE: its rows and its derivation, with no arrays (its array rows describe the arrays it would have; no file is written). An unwritten
-- input of a written object is kept so, so that the store never names an input it has no row for and a later run can make it again: provenance, not data.
-- An object with no row here is WRITTEN (its arrays are files). A recipe is never a cache hit; writing the object later fills its arrays in place (same id)
-- and removes its row here. IF NOT EXISTS: a store made before this table opens for writing and gains it (ObjectStore::open); read only, it has no recipes.
CREATE TABLE IF NOT EXISTS recipe (
  object_id TEXT PRIMARY KEY REFERENCES object (id) ON DELETE CASCADE
) STRICT, WITHOUT ROWID;

-- THE NODE THAT MADE AN OBJECT: the registered node that ran the object's operation when a pipeline made it (one operation may have several nodes). It is
-- outside the object's id (the id is the hash of the derivation alone, so recording it changes no id) and is what making the object again runs first (a
-- recipe read, `missing: recompute`). A made object with no row here was made before the table or not by a pipeline; an imported object has none.
-- IF NOT EXISTS: a store made before this table opens for writing and gains it (ObjectStore::open).
CREATE TABLE IF NOT EXISTS made_by_node (
  object_id TEXT PRIMARY KEY REFERENCES object (id) ON DELETE CASCADE,
  node      TEXT NOT NULL
) STRICT, WITHOUT ROWID;

-- a field: a cochain with values in a coefficient structure, or a map into a manifold (values_in)
CREATE TABLE field (
  object_id       TEXT PRIMARY KEY REFERENCES object (id),
  value_structure TEXT REFERENCES value_structure (name),
  number_system   TEXT REFERENCES number_system (name),
  n_components    INTEGER NOT NULL DEFAULT 1 CHECK (n_components >= 1),
  values_in       TEXT REFERENCES object (id),          -- a manifold whose points the values are (regions, directions, below/above)
  bundle          TEXT NOT NULL DEFAULT 'trivial' REFERENCES bundle (name),
  coordinate_system TEXT REFERENCES object (id),        -- a trivial bundle's fibre, itself a manifold
  connection_from TEXT REFERENCES object (id),          -- a tangent bundle's connection: a geometry field
  upper_order     INTEGER NOT NULL DEFAULT 0 CHECK (upper_order >= 0),
  lower_order     INTEGER NOT NULL DEFAULT 0 CHECK (lower_order >= 0),
  tensor_symmetry TEXT NOT NULL DEFAULT 'none' REFERENCES tensor_symmetry (name),
  twisted         INTEGER NOT NULL DEFAULT 0 CHECK (twisted IN (0, 1)),
  unit            TEXT NOT NULL DEFAULT '',             -- canonical exponents
  lower_bound     REAL,
  upper_bound     REAL,
  CHECK ((value_structure IS NULL) <> (values_in IS NULL)),
  CHECK ((value_structure IS NULL) = (number_system IS NULL)),
  CHECK (bundle <> 'tangent' OR connection_from IS NOT NULL),
  CHECK (lower_bound IS NULL OR upper_bound IS NULL OR lower_bound <= upper_bound)
) STRICT;
CREATE INDEX field_values_in ON field (values_in) WHERE values_in IS NOT NULL;

-- the domain of a field or a selection: one factor a manifold, its degree in it and whether on the dual cells (the factors are the operands of the
-- product; the product complex is never stored)
-- A MANIFOLD'S GRID: the cells that exist at each level, coarsest 0. A line's is closed form (level l: blocks of 2^(depth - l) samples from its first);
-- a surface's or a graph's is dyadic, its finest tile codes and vertex order the manifold's arrays `grid_codes` and `grid_order` (level l: code >> (depth - l)).
CREATE TABLE grid (
  manifold_id TEXT PRIMARY KEY REFERENCES object (id),
  kind        TEXT NOT NULL CHECK (kind IN ('time', 'dyadic')),
  depth       INTEGER NOT NULL CHECK (depth >= 0),      -- the finest level
  parameters  TEXT NOT NULL DEFAULT '{}'                -- JSON: the rule's numbers (pieces, measure, the method's)
) STRICT;

-- a manifold's named points: a regions manifold's labels (a labelling's code, name and colour a region), the vocabulary a dictionary held; searched by name
CREATE TABLE point_label (
  manifold_id TEXT NOT NULL REFERENCES object (id),
  point       INTEGER NOT NULL CHECK (point >= 0),
  code        INTEGER,                                  -- the code the source gave it (an atlas's label number)
  name        TEXT NOT NULL,
  colour      TEXT,                                     -- JSON [r, g, b] or [r, g, b, a], as the source gave it
  PRIMARY KEY (manifold_id, point)
) STRICT, WITHOUT ROWID;
CREATE INDEX point_label_name ON point_label (name, manifold_id);   -- a code by its name

CREATE TABLE factor (
  object_id   TEXT NOT NULL REFERENCES object (id),
  position    INTEGER NOT NULL CHECK (position >= 0),
  manifold_id TEXT NOT NULL REFERENCES object (id),
  degree      INTEGER NOT NULL CHECK (degree BETWEEN 0 AND 3),
  dual        INTEGER NOT NULL DEFAULT 0 CHECK (dual IN (0, 1)),
  level       INTEGER CHECK (level IS NULL OR level >= 0),   -- a level of the manifold's grid (its tiles); NULL: the cells themselves
  PRIMARY KEY (object_id, position),
  FOREIGN KEY (manifold_id, degree, dual) REFERENCES cells (manifold_id, degree, dual)
) STRICT, WITHOUT ROWID;
CREATE INDEX factor_on ON factor (manifold_id, degree, dual);   -- what lives on a manifold

-- a selection: a chain (members with coefficients, the array 'members'), or the preimage of one point under a map field
-- A SELECTION is a threshold on a field: a binary labelling of a grid level's cells (design §8b). What it stores is the value side: the field it
-- thresholds or the function made at its centres, and its centres and extents or value set, as the parameters it was made with (or output arrays when a
-- detector found them); its binary field is recomputed when read. A hand pick is the one stored binary field (a `members` array). A CODE makes it a
-- category, read in a lookup table (a points manifold whose points are the codes, named through point_label).
CREATE TABLE selection (
  object_id TEXT PRIMARY KEY REFERENCES object (id),
  oriented  INTEGER NOT NULL DEFAULT 0 CHECK (oriented IN (0, 1)),
  code      INTEGER,                                    -- its category
  lookup    TEXT REFERENCES object (id),                -- the lookup table its code is read in
  CHECK (lookup IS NULL OR code IS NOT NULL)
) STRICT;
CREATE INDEX selection_code ON selection (lookup, code);   -- the selections of a category

-- an operator: a stored one is a matrix, mapping one space to one other: its input x (in) and output y (out) are fields, by convention in code;
-- their manifold (NULL: any manifold), cell (degree, dual: one of the manifold's cells) and value structure are its columns. A general operator (a
-- library row) carries what it is; a bound one is made by it. Which code runs it on each engine belongs to the code, not the store.
CREATE TABLE operator (
  object_id           TEXT PRIMARY KEY REFERENCES object (id),
  library_id          TEXT,                            -- the declaration it is an instance of (the operations library's row, L-...; NULL: none)
  form                TEXT NOT NULL,                   -- the form an engine realises this one by
  linearity           TEXT NOT NULL REFERENCES linearity (name),
  in_manifold_id      TEXT REFERENCES object (id),     -- NULL: any manifold
  in_degree           INTEGER CHECK (in_degree IS NULL OR in_degree BETWEEN 0 AND 3),
  in_dual             INTEGER CHECK (in_dual IS NULL OR in_dual IN (0, 1)),
  in_value_structure  TEXT REFERENCES value_structure (name),
  out_manifold_id     TEXT REFERENCES object (id),     -- NULL: any manifold
  out_degree          INTEGER CHECK (out_degree IS NULL OR out_degree BETWEEN 0 AND 3),
  out_dual            INTEGER CHECK (out_dual IS NULL OR out_dual IN (0, 1)),
  out_value_structure TEXT REFERENCES value_structure (name),
  CHECK ((in_degree IS NULL) = (in_dual IS NULL)),     -- a cell is a degree and a side, so the foreign key below always applies to a bound end
  CHECK ((out_degree IS NULL) = (out_dual IS NULL)),
  FOREIGN KEY (in_manifold_id, in_degree, in_dual) REFERENCES cells (manifold_id, degree, dual),
  FOREIGN KEY (out_manifold_id, out_degree, out_dual) REFERENCES cells (manifold_id, degree, dual)
) STRICT;
CREATE INDEX operator_library ON operator (library_id) WHERE library_id IS NOT NULL;
CREATE INDEX operator_in ON operator (in_manifold_id);   -- the operators that take a field on a manifold (NULL: any)

-- ── arrays: descriptions of the Zarr arrays an object holds (bytes are files) ───────────────────────────────────────────────────────────────────
CREATE TABLE array (
  object_id  TEXT NOT NULL REFERENCES object (id),
  part       TEXT NOT NULL,                             -- values, members, boundary_1, data, indices, indptr, positions, ...
  layout     TEXT NOT NULL REFERENCES layout (name),
  dtype      TEXT REFERENCES dtype (name),              -- NULL only for an analytic part
  shape      TEXT NOT NULL,                             -- JSON list
  chunks     TEXT,                                      -- JSON list
  codecs     TEXT,                                      -- JSON
  fill_value TEXT,                                      -- JSON
  nnz        INTEGER,
  path       TEXT,                                      -- the Zarr array, relative to the dataset; NULL for an analytic part
  PRIMARY KEY (object_id, part),
  CHECK ((layout = 'analytic') = (path IS NULL)),
  CHECK ((layout = 'analytic') = (dtype IS NULL)),
  CHECK ((layout IN ('csr', 'csc')) = (nnz IS NOT NULL))
) STRICT, WITHOUT ROWID;

-- THE CLASSES' ATTRIBUTES: a class's stored properties are its tables' columns above; its derived ones (a manifold's kind, a field's domain, a
-- time line's rate, an operator's toolbox and layer from the operations library, ...) are the core classes' computed properties, written once in
-- C++ (properties_of, io/src/object_properties.cpp). No class is mapped to a view.
