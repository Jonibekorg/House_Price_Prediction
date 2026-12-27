# House price page

Static page for Vercel. Set **Root Directory** to `web`, framework preset "Other", no build command.

| File | Contents |
|---|---|
| `index.html`, `app.js` | The page. `app.js` repeats the pipeline steps (fill, log, scale, encode) in JavaScript |
| `model.js` | The fitted Ridge pipeline as plain numbers, its results on 733 held-out houses, and 60 of those houses to explore |

`python scripts/build_web_model.py path/to/AmesHousing.csv` rebuilds `model.js` from the public Ames data
(for example the `ames_raw` table of the R package AmesHousing, saved as CSV). In the browser console, `check()`
returns the largest price difference between the page and scikit-learn over the 60 houses (below one dollar).
