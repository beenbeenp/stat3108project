# Data

`quickdraw_cache/` holds the first 1,000 valid, unique drawings for each of six
categories (cat, dog, rabbit, car, bicycle, airplane) from Google's
[Quick, Draw! dataset](https://github.com/googlecreativelab/quickdraw-dataset),
simplified NDJSON format. Each line is one drawing with its `key_id`, category and
strokes in the order they were drawn.

The files are included so every experiment runs offline. If a file is missing,
`code/main.py` downloads the start of the official file again from
`https://storage.googleapis.com/quickdraw_dataset/full/simplified/<category>.ndjson`
and keeps the same first 1,000 valid, unique records.

`results/seed_17/split_manifest.csv` records which drawings went to the train,
validation and test sets. The split is made by drawing ID before any partial
image is rendered.

License: the drawings are by Google, Inc. and are shared under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
