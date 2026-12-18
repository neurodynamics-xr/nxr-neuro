/**
 * SAVE RESULTS BACK TO THE SUBJECT: made objects stored through the session into the subject's folder (`store` with `producer`, and `replace` only when the
 * caller confirms). The folder is a granted one (File System Access) opened with its writer lock; the session stores through io, as the command line does.
 *   Replacing a field stores its manifold with `replace` too, so to replace a thickness field and its pial surface the field is stored first, then the white.
 *   `conflicts` lists what a save would replace (a node of the same class and name already in the subject), so the page asks before it does.
 */
/* eslint-disable @typescript-eslint/no-explicit-any */
type Nxr = any

export interface SaveItem {
  /** the made object (a field before the manifolds it does not lie on: the caller orders them) */
  object: { id: string; name: string; class_name?: string }
  /** the name it is stored under */
  name: string
  /** what the maker says of how it was made (a JSON object); kept in the stored record's producer */
  producer?: Record<string, unknown>
}

export interface SaveResult { stored: string[]; replaced: string[] }

export class SaveResults {
  constructor(private readonly nxr: Nxr, private readonly session: any, private readonly root: string, private readonly subjectName: string) {}

  /** the names already stored in the subject, as `manifold:name` / `field:name`, for the items' class */
  async conflicts(items: readonly SaveItem[]): Promise<string[]> {
    const dataset = await this.nxr.open_dataset_io(this.root)
    const subject = await dataset.subject_io(this.subjectName)
    const taken = new Set<string>()
    for (const m of await subject.manifolds_io()) taken.add(`manifold:${m.name}`)
    for (const f of await subject.fields_io()) taken.add(`field:${f.name}`)
    return items.map((i) => `${classOf(i.object)}:${i.name}`).filter((k) => taken.has(k))
  }

  /** store the items in order; `replace` only after the caller has confirmed the conflicts */
  async save(items: readonly SaveItem[], options: { replace: boolean }): Promise<SaveResult> {
    const conflicts = options.replace ? await this.conflicts(items) : []
    await this.session.open_subject_io(this.root, this.subjectName)
    const stored: string[] = []
    for (const item of items) {
      const args: Record<string, unknown> = { id: item.object.id, name: item.name }
      if (options.replace) args.replace = true
      if (item.producer) args.producer = JSON.stringify(item.producer)
      await this.session.run_io('store', args)
      stored.push(`${classOf(item.object)}:${item.name}`)
    }
    return { stored, replaced: conflicts }
  }
}

const classOf = (o: { class_name?: string }): string => String(o.class_name ?? '').toLowerCase()
