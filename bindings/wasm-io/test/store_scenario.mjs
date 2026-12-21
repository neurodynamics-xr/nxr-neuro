// STORING TO A GRANTED FOLDER, the scenario every check runs (Node on an in-memory folder, test/store.test.mjs; Chrome on the origin-private file system,
// tools/browser_store.mjs): made objects stored by a standalone sequencer, an undo across the stores, then read back by a new module instance.
// Synthetic objects only. `check(ok, what)` is the caller's assertion.
export const P = Float64Array.from([1, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1]);
export const F = Int32Array.from([0, 2, 4, 2, 1, 4, 1, 3, 4, 3, 0, 4, 2, 0, 5, 1, 2, 5, 3, 1, 5, 0, 3, 5]);
export const VALUES = Float64Array.from({ length: 6 }, (_, i) => Math.cos(0.7 * i));
/** a stored surface states the frame its positions are in (a store is refused without one) */
export const FRAME = { name: 'scs', unit: 'mm' };
export const MEASURED = [10, 20, 30];   // the measurements read back, one a part

/** store a made manifold, a field on it, a labelling and a measurement of its parts (a field on them); undo and redo across the stores. Returns their ids. */
export async function store(nxr, root, check) {
  await nxr.create_dataset(root);
  await nxr.create_subject(root, 'S1');
  const s = new nxr.Session();
  new nxr.Replica(s, 'sequencer');   // standalone: it orders its own operations and writes through a writer of its own a store
  check((await s.open_subject_io(root, 'S1')).result === 'applied', 'the subject opens');
  const surface = nxr.Manifold.surface(nxr.array(P, [6, 3]), nxr.array(F, [8, 3]), 'octahedron', null, FRAME);
  const stored = await s.store_io(surface);
  check(stored.result === 'applied', `the manifold is stored (${stored.result})`);
  const front = s.make_selection(surface, [0, 1, 2], 'front');
  check(front.result === 'applied', 'a selection is made on the stored manifold');
  const field = nxr.Field.made(surface, VALUES, 'cosine');
  const lobes = nxr.Field.labelling(surface, Int32Array.from([0, 0, 1, 1, 2, 2]), ['a', 'b', 'c'], 0, 'lobes');
  const area = nxr.Field.made(lobes.parts, Float64Array.from(MEASURED), 'lobes/test_area', 'scalar', 'm2');   // a measurement of the labelling's parts
  for (const made of [field, lobes, area]) { const r = await s.store_io(made); check(r.result === 'applied', `${made.name} is stored (${r.result})`); }
  // undo across the stores: the selection made before them leaves play and comes back; what was stored stays stored
  const made = s.state.selections.length;
  s.undo();
  check(s.state.selections.length === made - 1 && field.stored && area.stored, 'an undo across the stores takes the selection back, the stores stay');
  s.redo();
  check(s.state.selections.length === made, 'the redo brings it back');
  return { surface: surface.id, field: field.id, lobes: lobes.id, area: area.id };
}

/** read them back (a module instance that did not store them): the values as stored */
export async function read(nxr, root, ids, check) {
  const subject = await (await nxr.open_dataset_io(root)).subject_io('S1');
  const surface = await subject.manifold_io(ids.surface);
  check(surface.n_vertices === 6 && surface.stored, 'the manifold reads back');
  const field = await subject.field_io(ids.field);
  const values = Array.from(await field.array_io('values'));
  check(values.length === 6 && values.every((v, i) => v === VALUES[i]), `the field's values read back (${values})`);
  const area = await subject.field_io(ids.area);
  const measured = Array.from(await area.array_io('values'));
  check(area.id === ids.area && measured.join() === MEASURED.join(), `the measurements read back (${measured})`);
  return { values, measured };
}
