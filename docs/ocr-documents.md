# OCR documents on disk (format version 1)

`micrinf ocr FILE` saves every page it reads as a document folder under the OCR home; the app reads the same layout.
The code that writes it is `crates/micrinf-ocr/src/store`.

Home: `$MICRINF_HOME/ocr` (default `~/.micrinf/ocr`), or the folder given with `--out-dir`. `--no-save` writes nothing.
Each input file is one document (a PDF has one page per PDF page read); folders are not accepted as input.

## index.json
```json
{ "version": 1,
  "docs": [ { "id": "3f9a1c07b2e4", "name": "report.png", "path": "/abs/path/report.png",
              "sha256": "<64 hex>", "pages": 1, "bytes": 123456,
              "created": "2026-12-18T12:00:00Z", "updated": "2026-12-18T12:00:00Z",
              "status": "done", "error": null, "replaced_by": null, "progress": null,
              "options": { "lm_int8": false, "chart": false, "seal": false } } ] }
```
- `pages`: the pages of the document (for a running one: the pages that will be read).
- `progress`: while `status` is `"running"`, `{ "done": 3, "total": 10 }` (pages read so far, pages to read), updated after
  every chunk of pages; `null` when the document is done; a failed one keeps the progress it had. Entries without the field (older
  versions) have no progress: readers treat a missing field as `null`.
- `id` = first 12 hex chars of the source file's sha256. Folder names never contain file names.
- `status`: `"running"` while the CLI works (entry written first), `"done"`, or `"failed"` with `error` text.
- `run`: while `status` is `"running"`, the name of a file in this folder (`.run-<time>-<pid>-<n>.lock`) that the CLI keeps locked until it
  ends. A file that is gone or not locked means that the conversion was stopped (killed, out of memory). The next conversion and
  `micrinf ocr --recover`, which the app calls, then end the entry and remove the folders that run left (`docs/.tmp-…`, `docs/.old-…`).
- `previous`: while a document that was already done is converted again, its earlier entry. When the new conversion fails or is
  stopped, that entry comes back with the reason in `error`; its folder was never changed.
- Written atomically (temp file + rename). Several CLIs may run one after another; an update takes an advisory file lock (`flock`) on `index.lock` and replaces the file atomically. The app takes the same lock when it deletes a document.
- `kind`: `"markdown"` for a Markdown file that is kept as it is (see below); absent for a converted document (readers treat a missing field as a converted document, and ignore kinds they do not know).
- A path already in the index with new content: new entry, old entry gets `"replaced_by": <new id>`. Nothing is deleted.

## docs/<id>/
- `meta.json`: the index entry plus `models` (names, versions, formats), `micrinf_version`, `timings` (per stage, ms).
- `document.md`: Markdown of all pages, pages separated by `\n\n---\n\n` (same as the CLI's stdout).
- `document.json`:
```json
{ "version": 1,
  "pages": [ { "page": 1, "width": 1240, "height": 1753, "image": "pages/p0001.jpg",
               "regions": [ { "id": 0, "label": "table", "score": 0.998,
                              "bbox": [58, 321, 1186, 1617], "quad": [[x,y],[x,y],[x,y],[x,y]],
                              "order": 1, "group_id": 2, "text": "...", "markdown": "...",
                              "image": "imgs/p0001_img_in_table_box_58_321_1186_1617.jpg" } ] } ] }
```
  - Coordinates are pixels of the ORIGINAL page (`width` x `height`), even if `pages/*.jpg` is smaller. For a PDF that is the page as it is read (drawn at 200 dpi): the layout model sees the page drawn at 144 dpi, as the original pipeline does, and its regions are scaled to the reading drawing, so boxes, `width`/`height` and the saved page image always belong to the same drawing.
  - `order`: the number of a region that is read in the flow of the text (1-based) or null. Pictures, charts, tables and captions (`figure_title`) have no number but ARE in the Markdown, at their place: the regions are listed in reading order, and `markdown` (null: not in it) says whether a region is in the Markdown (header, footer, number, ... are not).
  - `text`: the recognizer's raw output; `markdown`: what this region contributes to document.md (null if none).
  - `image`: only for regions kept as pictures. In the Markdown a picture is `![alt](imgs/...)`: the alt text is the `figure_title` nearest to it (same columns, within 12 % of the page height, a caption below it before a title above it), one line of at most 120 characters with `\ [ ] ` < > * _` escaped, else `Figure` (`Chart` for a chart). A table the recognizer cannot read (its crop is too thin) is kept as a picture with the alt text `Table`.
- `pages/p0001.jpg`: the page as read, JPEG quality 85, longest side at most 2000 px.
- `imgs/`: picture crops (upstream names prefixed with `p<page>_`).
- The whole folder is written into `docs/.tmp-<id>-<run>` (`<run>` as in the lock file's name) and renamed over `docs/<id>` at the end.

## Markdown files as documents
A `.md` or `.markdown` file is not converted, only stored (`micrinf ocr --keep FILE…`, `store::markdown`; no models are read, so it
works without the OCR model and with the app's OCR switch off). Its `id` is the first 12 hex digits of the sha256 of its bytes; the
entry is `"status": "done"`, `"kind": "markdown"`, `"pages": 0`, and the folder holds `document.md` (the file as it is),
`document.json` (`{"version": 1, "pages": []}`) and `meta.json`. The file must be UTF-8 and at most 8 MB. The index is changed under
`index.lock` and the folder is written next to its place and renamed, as for a converted document. The same content again (under any
name) is not stored twice: the entry stays as it is. Pictures the file refers to are not copied; the review shows the Markdown
only, at the full width.

## Details of this implementation
- A PDF read again with another `--pages` selection has the same `id` (the id is the file's hash) and replaces the folder.
- A document of the same content again (same `id`) keeps its `created` and has its folder replaced: the new folder is
  complete before the old one steps aside (`docs/.old-<id>-<run>`, removed after the rename).
- `replaced_by` is set on the entries of the same `path` with another `id` when a file with new content is read or a changed
  Markdown file is kept; it is taken back when the conversion of the new content fails.
- `failed` carries the error text of a CLI that stopped with an error.
- Picture crops are JPEG quality 90, the page image quality 85 (area-averaged down to 2000 px when larger).
- `models` in `meta.json` names the recognizer and layout models with their weight format; `timings` are milliseconds
  per stage of the run that read the document.

## Where this differs from the upstream pipeline
- Text inside a picture is not read as text as well (`crates/micrinf-ocr/src/inside.rs`): a region that is not a picture and
  of which at least 90 % lies inside an `image`, `chart` or `seal` region is dropped before recognition; the reading numbers
  close up. Not dropped: tables, header and footer pictures, and anything inside a picture that is more than 70 % of the
  page (a scanned or photographed page labelled as one picture keeps its text). A caption outside the picture stays.
  `MICRINF_OCR_INSIDE=0` turns it off (for comparing with the upstream result).
- Two text boxes that overlap by a part of a line are trimmed (`trim.rs`).

## The app
- The OCR model is the folder `PaddleOCR-VL-1.8-Mac` of the models folder (Settings › Models › Models folder); there is no
  folder setting of its own. `micrinf ocr` finds it there by itself (`$MICRINF_OCR_MODEL` and `$MICRINF_OCR_LAYOUT`, both
  set, replace it). Settings › Models › OCR models downloads and removes it; the models are in memory only while a
  conversion runs.
- Settings › Models › OCR models has a switch for the model (an app setting, `ocr_enabled`, on by default). On: documents
  can be converted. Off: the app does not use the model and its files stay on disk; a conversion that is running finishes,
  nothing new starts and waiting files wait; the Documents panel says it is off, with a button that turns it on, and the list
  stays usable. Turning it on without the files asks, then downloads (a stopped download resumes). Removing the files is a
  separate, quiet action that is shown only while the switch is off. The table shows about 3 GB of memory (measured peak GPU
  memory of a conversion: 2.3 to 2.8 GB), used only while converting (`micrinf_models::ocr::MEMORY_BYTES`).
- The Documents panel (⌘D) lists the documents; File › Add Document… (⇧⌘O) or a drop on the panel or on a
  document in review converts PDFs and pictures and keeps Markdown files as they are; a drop on the chat attaches them as before. "Show in Finder" opens the document's
  own folder `docs/<id>/`.
