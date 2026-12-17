-- THE OBJECT STORE (format 100). Four classes of object (manifold, field, selection, operator), each IMMUTABLE and identified by how it was made:
-- a made object's id is the hash of its derivation (the operator, the input objects by slot, the parameters, the code version) and its output
-- slot; an imported object's id is the hash of its source (path, size, modification time, importer version). Names are refs, apart from identity:
-- recomputing or re-importing moves a ref and never changes an object. The types of an object are rows (one type table a class, a factor table
-- for the domain of fields and selections, slots for operators): every check is answered from rows, never by reading an array. Arrays are files
-- of the Zarr tree, described here (array); no array bytes are stored in this database. There is no status column and no trigger: an object
-- written is complete (one transaction writes the object, its derivation, its types and its arrays' rows, then moves the ref).
-- One store a package (a subject's or the template's `store.sqlite`); ids are global (hashes), so a derivation may name an object of another package.
-- Vocabularies are tables seeded here and read-only: every host reads them from one place.
PRAGMA user_version = 100;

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

CREATE TABLE engine (name TEXT PRIMARY KEY, meaning TEXT NOT NULL) STRICT;
INSERT INTO engine VALUES
  ('cpp',     'C++ on the CPU'),
  ('pytorch', 'PyTorch: cpu, cuda, mps'),
  ('tsl',     'three.js TSL on WebGPU, the device the charts draw with'),
  ('wgsl',    'raw WebGPU on its own device');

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
-- the recipe: an operator applied to input objects by slot, with parameters, by a version of its code; its id the hash of these
CREATE TABLE derivation (
  id           TEXT PRIMARY KEY,
  operator_id  TEXT NOT NULL REFERENCES object (id) DEFERRABLE INITIALLY DEFERRED,
  parameters   TEXT NOT NULL DEFAULT '{}',   -- JSON, canonical
  code_version TEXT NOT NULL
) STRICT;

CREATE TABLE derivation_input (
  derivation_id TEXT NOT NULL REFERENCES derivation (id),
  slot          TEXT NOT NULL,
  position      INTEGER NOT NULL DEFAULT 0,   -- a slot that takes several objects
  object_id     TEXT NOT NULL REFERENCES object (id) DEFERRABLE INITIALLY DEFERRED,
  PRIMARY KEY (derivation_id, slot, position)
) STRICT, WITHOUT ROWID;
CREATE INDEX derivation_input_object ON derivation_input (object_id);   -- what was made from an object

CREATE TABLE object (
  id            TEXT PRIMARY KEY,
  class         TEXT NOT NULL REFERENCES object_class (name),
  derivation_id TEXT REFERENCES derivation (id) DEFERRABLE INITIALLY DEFERRED,
  output        TEXT,                         -- the derivation's output slot this object is
  import_source TEXT,                         -- JSON: path, size, mtime_ns, importer and its version
  home          TEXT,                         -- NULL: this package holds its arrays; else the package (its subject id) that does. An object of another
                                              -- package (a template's surface, a subject's result the template averages) is a row here with its type
                                              -- rows copied: objects never change, so the copies never go stale
  created_utc   TEXT NOT NULL,
  CHECK ((derivation_id IS NULL) = (output IS NULL)),
  CHECK ((derivation_id IS NULL) <> (import_source IS NULL))
) STRICT;
CREATE UNIQUE INDEX object_made ON object (derivation_id, output) WHERE derivation_id IS NOT NULL;   -- reuse: one lookup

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
-- a manifold is a cell complex: its cells by rank (the boundaries are arrays: part 'boundary_<k>'); geometry is fields on it
CREATE TABLE manifold_type (
  object_id TEXT PRIMARY KEY REFERENCES object (id),
  n0        INTEGER NOT NULL CHECK (n0 >= 0),
  n1        INTEGER CHECK (n1 IS NULL OR n1 >= 0),
  n2        INTEGER CHECK (n2 IS NULL OR (n1 IS NOT NULL AND n2 >= 0)),
  n3        INTEGER CHECK (n3 IS NULL OR (n2 IS NOT NULL AND n3 >= 0)),
  rank      INTEGER GENERATED ALWAYS AS (CASE WHEN n3 IS NOT NULL THEN 3 WHEN n2 IS NOT NULL THEN 2 WHEN n1 IS NOT NULL THEN 1 ELSE 0 END) VIRTUAL   -- derived
) STRICT;

-- a field: a cochain with values in a coefficient structure, or a map into a manifold (values_in)
CREATE TABLE field_type (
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
CREATE INDEX field_values_in ON field_type (values_in) WHERE values_in IS NOT NULL;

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
  PRIMARY KEY (object_id, position)
) STRICT, WITHOUT ROWID;
CREATE INDEX factor_on ON factor (manifold_id, degree, dual);   -- what lives on a manifold

-- a selection: a chain (members with coefficients, the array 'members'), or the preimage of one point under a map field
-- A SELECTION is a threshold on a field: a binary labelling of a grid level's cells (design §8b). What it stores is the value side: the field it
-- thresholds or the function made at its centres, and its centres and extents or value set, as its derivation's parameters (or output arrays when a
-- detector found them); its binary field is recomputed when read. A hand pick is the one stored binary field (a `members` array). A CODE makes it a
-- category, read in a lookup table (a points manifold whose points are the codes, named through point_label).
CREATE TABLE selection_type (
  object_id TEXT PRIMARY KEY REFERENCES object (id),
  oriented  INTEGER NOT NULL DEFAULT 0 CHECK (oriented IN (0, 1)),
  code      INTEGER,                                    -- its category
  lookup    TEXT REFERENCES object (id),                -- the lookup table its code is read in
  CHECK (lookup IS NULL OR code IS NOT NULL)
) STRICT;
CREATE INDEX selection_code ON selection_type (lookup, code);   -- the selections of a category

-- an operator: a function with typed slots; a general operator (a library row) carries what it is, a bound one is a derivation of it
CREATE TABLE operator_type (
  object_id  TEXT PRIMARY KEY REFERENCES object (id),
  library_id TEXT,                                      -- the declaration it is an instance of (the operations library's row, L-...; NULL: none)
  form       TEXT NOT NULL,                             -- the form an engine realises this one by
  linearity  TEXT NOT NULL REFERENCES linearity (name)
) STRICT;
CREATE INDEX operator_library ON operator_type (library_id) WHERE library_id IS NOT NULL;

CREATE TABLE slot (
  operator_id     TEXT NOT NULL REFERENCES object (id),
  direction       TEXT NOT NULL CHECK (direction IN ('in', 'out')),
  position        INTEGER NOT NULL CHECK (position >= 0),
  name            TEXT NOT NULL,
  class           TEXT NOT NULL REFERENCES object_class (name),
  manifold_id     TEXT REFERENCES object (id),          -- NULL: any manifold
  degree          INTEGER CHECK (degree IS NULL OR degree BETWEEN 0 AND 3),
  dual            INTEGER CHECK (dual IS NULL OR dual IN (0, 1)),
  value_structure TEXT REFERENCES value_structure (name),
  unit_rule       TEXT,                                 -- how the output's unit follows from the inputs'
  acts_on_factor  INTEGER,                              -- the input factor an operator on one factor acts on
  PRIMARY KEY (operator_id, direction, position),
  UNIQUE (operator_id, direction, name)
) STRICT, WITHOUT ROWID;
CREATE INDEX slot_on ON slot (direction, manifold_id);   -- the operators that take a field on a manifold

CREATE TABLE realisation (
  operator_id  TEXT NOT NULL REFERENCES object (id),
  engine       TEXT NOT NULL REFERENCES engine (name),
  code         TEXT NOT NULL,                           -- where the code is (a symbol, a module path)
  code_version TEXT NOT NULL,
  PRIMARY KEY (operator_id, engine)
) STRICT, WITHOUT ROWID;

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

-- THE CLASSES' ATTRIBUTES (design §8c, one layer): each view's row is its class's attributes, every column named as the class names it; the generator
-- writes the classes' accessors from these columns, and nothing renames or computes an attribute elsewhere.
-- Everything from here on is the CODE's, made by every connection when it opens a store (temporary), never kept in a store file.

-- THE OPERATIONS LIBRARY: the abstract declarations runtime operators are made from (what each operation is), with no object id; filled from the
-- code's library (io/operations/library.csv). A store holds an operator object only when an object it keeps was made by it.
CREATE TABLE operation (
  library_id    TEXT PRIMARY KEY,
  name          TEXT,
  signature     TEXT,
  form          TEXT,
  family        TEXT,
  toolbox       TEXT,
  linearity     TEXT,
  maths         TEXT,
  cell_form     TEXT,
  spectral_form TEXT,
  tags          TEXT
) STRICT;

-- a manifold's POSITIONS: its degree-0 torsor field, with the frame, the unit and (a regular grid's) origin and spacing it was made with
CREATE VIEW manifold_positions AS
SELECT x.manifold_id AS manifold_id, x.object_id AS field_id, p.coordinate_system AS coordinate_system, p.unit AS unit,
       CAST(CASE WHEN json_extract(d.parameters, '$.type') = 'regular grid' THEN json_extract(d.parameters, '$.origin') END AS REAL) AS origin,
       CAST(CASE WHEN json_extract(d.parameters, '$.type') = 'regular grid' THEN json_extract(d.parameters, '$.spacing') END AS REAL) AS spacing
FROM factor x JOIN field_type p ON p.object_id = x.object_id AND p.value_structure = 'torsor'
JOIN object o ON o.id = x.object_id LEFT JOIN derivation d ON d.id = o.derivation_id
WHERE x.degree = 0;

-- a manifold: its cell counts, rank and convenience kind (points, line, curve, graph, surface, tetrahedral), its grid, its positions' frame and unit;
-- a regular line's origin and spacing (and a time line's rate); its points' names (point labels)
CREATE VIEW manifold_attributes AS
SELECT m.object_id AS object_id,
       CAST(CASE m.rank WHEN 3 THEN 'tetrahedral' WHEN 2 THEN 'surface'
            WHEN 1 THEN (CASE
              WHEN EXISTS (SELECT 1 FROM array a WHERE a.object_id = m.object_id AND a.part = 'cells_1') THEN 'graph'
              WHEN EXISTS (SELECT 1 FROM factor x JOIN field_type p ON p.object_id = x.object_id
                           WHERE x.manifold_id = m.object_id AND x.degree = 0 AND p.value_structure = 'torsor' AND p.n_components >= 2) THEN 'curve'
              ELSE 'line' END)
            ELSE 'points' END AS TEXT) AS kind,
       m.rank AS rank, m.n0 AS n_vertices, m.n1 AS n_edges, m.n2 AS n_faces, m.n3 AS n_volumes,
       g.kind AS grid, g.depth AS grid_depth, g.parameters AS grid_parameters,
       CAST(json_extract(g.parameters, '$.measure') AS REAL) AS measure,
       (SELECT q.coordinate_system FROM manifold_positions q WHERE q.manifold_id = m.object_id LIMIT 1) AS coordinate_system,
       (SELECT q.unit FROM manifold_positions q WHERE q.manifold_id = m.object_id LIMIT 1) AS unit,
       (SELECT q.origin FROM manifold_positions q WHERE q.manifold_id = m.object_id AND q.spacing IS NOT NULL LIMIT 1) AS origin,
       (SELECT q.spacing FROM manifold_positions q WHERE q.manifold_id = m.object_id AND q.spacing IS NOT NULL LIMIT 1) AS spacing,
       CAST((SELECT 1.0 / q.spacing FROM manifold_positions q WHERE q.manifold_id = m.object_id AND q.unit = 's' AND q.spacing > 0 LIMIT 1) AS REAL) AS rate,
       CASE WHEN EXISTS (SELECT 1 FROM point_label l WHERE l.manifold_id = m.object_id)
            THEN (SELECT json_group_array(l.name ORDER BY l.point) FROM point_label l WHERE l.manifold_id = m.object_id) END AS names
FROM manifold_type m LEFT JOIN grid g ON g.manifold_id = m.object_id;

-- a field: its values' structure and its reading as a value type; its domain (the factor's kind for one factor; image or volume for two or three
-- lines, a grid that is no object of its own; product otherwise), its factors in order, the cell its values sit on; its values array
CREATE VIEW field_attributes AS
SELECT f.object_id AS object_id, f.value_structure AS value_structure, f.number_system AS number_system, f.n_components AS n_components,
       f.unit AS unit, f.values_in AS values_in, f.coordinate_system AS coordinate_system,
       CAST(CASE
         WHEN f.values_in IS NOT NULL THEN 'integer'
         WHEN f.value_structure = 'ordered_vector_space' AND f.number_system = 'real' AND f.n_components = 1 THEN 'scalar'
         WHEN f.value_structure = 'ordered_group' AND f.number_system = 'integer' AND f.n_components = 1 THEN 'integer'
         WHEN f.value_structure = 'vector_space' AND f.number_system = 'complex' AND f.n_components = 1 THEN 'complex'
         WHEN f.value_structure = 'vector_space' AND f.number_system = 'real' AND f.n_components = 2 THEN 'vector2'
         WHEN f.value_structure = 'vector_space' AND f.number_system = 'real' AND f.n_components = 3 THEN 'vector3'
         WHEN f.value_structure = 'group' AND f.number_system = 'real' AND f.n_components = 4 THEN 'quaternion'
         WHEN f.value_structure = 'vector_space' AND f.number_system = 'real' AND f.n_components = 9 THEN 'matrix3'
         WHEN f.value_structure = 'vector_space' AND f.number_system = 'complex' AND f.n_components = 9 THEN 'hermitian3'
         WHEN f.value_structure = 'torsor' THEN 'position'
         END AS TEXT) AS value_type,
       CAST((SELECT count(*) FROM factor x WHERE x.object_id = f.object_id) AS INTEGER) AS n_factors,
       CAST((SELECT coalesce(sum(x.degree), 0) FROM factor x WHERE x.object_id = f.object_id) AS INTEGER) AS degree,
       CAST((SELECT CASE
                WHEN count(*) = 1 THEN max(k.kind)
                WHEN count(*) = sum(k.kind = 'line') AND count(*) = 2 THEN 'image'
                WHEN count(*) = sum(k.kind = 'line') AND count(*) = 3 THEN 'volume'
                ELSE 'product' END
             FROM factor x JOIN manifold_attributes k ON k.object_id = x.manifold_id WHERE x.object_id = f.object_id) AS TEXT) AS domain,
       (SELECT json_group_array(x.manifold_id ORDER BY x.position) FROM factor x WHERE x.object_id = f.object_id) AS factors,
       CAST(coalesce((SELECT x.degree || CASE WHEN x.dual THEN '*' ELSE '' END FROM factor x JOIN manifold_attributes k ON k.object_id = x.manifold_id
                      WHERE x.object_id = f.object_id AND k.kind <> 'line' ORDER BY x.position DESC LIMIT 1), '0') AS TEXT) AS cell,
       a.dtype AS data_type, a.layout AS layout, a.nnz AS nnz, a.shape AS shape,
       -- a TIME-RESOLVED field's: the time line among its factors (its rate and samples), the points of the others (its channels)
       CAST((SELECT k.rate FROM factor x JOIN manifold_attributes k ON k.object_id = x.manifold_id
        WHERE x.object_id = f.object_id AND k.rate IS NOT NULL ORDER BY x.position LIMIT 1) AS REAL) AS rate,
       CAST((SELECT k.n_vertices FROM factor x JOIN manifold_attributes k ON k.object_id = x.manifold_id
        WHERE x.object_id = f.object_id AND k.rate IS NOT NULL ORDER BY x.position LIMIT 1) AS INTEGER) AS n_samples,
       CAST(CASE WHEN EXISTS (SELECT 1 FROM factor x JOIN manifold_attributes k ON k.object_id = x.manifold_id WHERE x.object_id = f.object_id AND k.rate IS NOT NULL)
            THEN (SELECT round(exp(sum(ln(k.n_vertices)))) FROM factor x JOIN manifold_attributes k ON k.object_id = x.manifold_id
                  WHERE x.object_id = f.object_id AND k.rate IS NULL AND k.n_vertices > 0) END AS INTEGER) AS n_channels,
       -- a labelling's: the names of its codes (its lookup table's point labels)
       (SELECT k.names FROM manifold_attributes k WHERE k.object_id = f.values_in) AS names
FROM field_type f LEFT JOIN array a ON a.object_id = f.object_id AND a.part = 'values';

-- an operator: its place in the library (its toolbox's layer: 0 mathematics, 1 spaces, 2 domain compositions, 3 analyses), its two ends, its matrix
CREATE VIEW operator_attributes AS
SELECT o.object_id AS object_id, o.library_id AS library_id, d.name AS name, o.form AS form, o.form AS kind, d.family AS family,
       d.toolbox AS toolbox, t.layer AS layer, d.maths AS maths, o.linearity AS linearity, CASE WHEN o.linearity = 'linear' THEN 'true' ELSE 'false' END AS linear,
       i.manifold_id AS from_manifold, CAST(i.degree || CASE WHEN i.dual THEN '*' ELSE '' END AS TEXT) AS from_cell, i.value_structure AS from_value_structure,
       u.manifold_id AS to_manifold, CAST(u.degree || CASE WHEN u.dual THEN '*' ELSE '' END AS TEXT) AS to_cell, u.value_structure AS to_value_structure,
       a.layout AS layout, a.dtype AS data_type, a.nnz AS nnz,
       CAST(CASE WHEN a.part = 'values' AND json_array_length(a.shape) = 2 THEN json_extract(a.shape, '$[0]') END AS INTEGER) AS n_rows,
       CAST(CASE WHEN a.part = 'values' AND json_array_length(a.shape) = 2 THEN json_extract(a.shape, '$[1]') END AS INTEGER) AS n_cols
FROM operator_type o LEFT JOIN operation d ON d.library_id = o.library_id LEFT JOIN toolbox t ON t.name = d.toolbox
LEFT JOIN slot i ON i.operator_id = o.object_id AND i.direction = 'in' AND i.position = 0
LEFT JOIN slot u ON u.operator_id = o.object_id AND u.direction = 'out' AND u.position = 0
LEFT JOIN array a ON a.object_id = o.object_id AND a.part IN ('values', 'data');

-- a selection: how it is cut (cells: a stored pick; centres: cut at extents around centres, given or found as [start, stop, code] spans; values: a
-- stored field's value set), its category, its manifold and factors, the cell and grid level it is read on, its size
CREATE VIEW selection_attributes AS
SELECT s.object_id AS object_id,
       CAST(CASE WHEN a.object_id IS NOT NULL THEN 'cells'
                 WHEN e.object_id IS NOT NULL OR json_extract(d.parameters, '$.centres') IS NOT NULL THEN 'centres'
                 WHEN d.id IS NOT NULL THEN 'values'
                 ELSE 'selection' END AS TEXT) AS kind,
       s.code AS code, s.lookup AS lookup,
       f.manifold_id AS manifold, f.degree AS degree, f.dual AS dual, f.level AS level,
       CAST(coalesce(f.degree, 0) || CASE WHEN f.dual THEN '*' ELSE '' END AS TEXT) AS cell,
       (SELECT json_group_array(x.manifold_id ORDER BY x.position) FROM factor x WHERE x.object_id = s.object_id) AS factors,
       CAST(json_extract(a.shape, '$[0]') AS INTEGER) AS n_elements,
       CAST(coalesce(json_extract(e.shape, '$[0]'), json_array_length(json_extract(d.parameters, '$.centres'))) AS INTEGER) AS n_centres,
       CAST(json_extract(d.parameters, '$.function') AS TEXT) AS function,
       json_extract(d.parameters, '$.centres') AS centres, json_extract(d.parameters, '$.extents') AS extents,
       json_extract(d.parameters, '$.values') AS "values", CAST(json_extract(d.parameters, '$.unit') AS TEXT) AS unit,
       (SELECT i.object_id FROM derivation_input i WHERE i.derivation_id = d.id AND i.slot = 'field' AND i.position = 0) AS field
FROM selection_type s
JOIN object o ON o.id = s.object_id
LEFT JOIN array a ON a.object_id = s.object_id AND a.part = 'members' AND a.layout <> 'analytic'
LEFT JOIN array e ON e.object_id = s.object_id AND e.part = 'spans'
LEFT JOIN derivation d ON d.id = o.derivation_id
LEFT JOIN factor f ON f.object_id = s.object_id AND f.position = 0;

