# Linking forms, pages and fields

Loaded into every Claude chat in petey-2, petey, petey-dataset and petey-review through each repo's CLAUDE.md.
Andrew works from the review page (http://localhost:5005), so anything he might want to look at is a link to it.

## The rule

Every form, page, field, grid, block or group named in a reply is a link that opens it on the review page. Don't wait
to be asked. This covers prose, tables, lists of results and docs written for Andrew. It applies in analysis output
too: carry the form id and field id through every analysis so links are built from ids, never from names copied by
hand.

## Formats

| What | Link | Label |
|---|---|---|
| form | `http://localhost:5005/#review/<form id>` | the review id, `lib__acord125` |
| page | `http://localhost:5005/#review/<form id>/p<n>` | `lib__acord125 p2` |
| field | `http://localhost:5005/#review/<form id>/<field id>` | the field code, `acord125_2_8` |
| grid | `http://localhost:5005/#grids/<form id>/p4-G3` | `lib__i130 p4-G3` |
| block | `http://localhost:5005/#blocks/<form id>/BT4-2` | `lib__cms855b BT4-2` |
| group | `http://localhost:5005/#groups/<form id>/<group name>` | the group name |

- The form id is the review id: a section prefix plus the blueprint name (`lib__`, `je__`, `bm__`, `fl__`, `nov3__`,
  ...). Some forms come in more than one edition (`lib__i130`, `je__i130`), so name the one meant.
- The field id is `x_petey_id` (`2_8` = page 2, field 8). A field name works in the link too, but use ids.
- The field code is `<blueprint file stem>_<field id>`, which is what the review page shows. Add the field name after
  it only as a hint.
- A page link works on every tab. If a field or group is literally named `p3`, the link goes to that instead.
- Grid, block and group links also take a field name and open whatever holds that field.

## Building and checking links

Build links with the helper. It accepts a review id or a blueprint name and checks pages and fields against the
running review page:

    cd ~/Documents/code/petey-dataset && venv/bin/python scripts/link.py acord125 p2 2_8
    venv/bin/python scripts/link.py lib__i130 p4-G3 --tab grids

It prints one markdown link per argument and refuses pages, fields and ambiguous names that don't exist. Importing
`resolve` and `link` from `scripts/link.py` does the same for a whole list.

- The server lists forms as of its last start, so a form added since then needs the page's reboot button before its
  link works.
- Block numbers change when blocks are redrawn (BT25 became BT26). Check the current id before linking a block.
- A grid that was set aside ("not a grid", split) has no card. Link its top-left field on the Review tab instead.
- If the review page isn't the point (a blank PDF, for example), use a relative link to the file.
