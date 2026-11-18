# SMNC project website

Open [index.html](index.html) in a browser to view the interactive project page for *Structurally Separated DAG Learning with Multi-Scale Normalized Closure*. All figures, data, equations, and scripts are embedded in that file. The walkthrough and experiment replay work offline.

## Folders

| Folder | Contents |
| --- | --- |
| [source](source/) | Page template, styles, interactive figures, and the [editable mathematical derivation](source/method.md) |
| [experiment-data](experiment-data/) | Linear and nonlinear benchmark values and the recorded 16-node cycle trajectories |
| [previews](previews/) | [Desktop](previews/method-desktop.png) and [mobile](previews/method-mobile.png) screenshots of the method section |
| [references](references/) | [Semiring derivation notes](references/walk-sum-to-smnc.md) and [sources for the results](references/source-verification.md) |

## Edit and preview

Edit the prose and LaTeX in `source/method.md`, the surrounding page in `source/page.html`, and the interactions in `source/page.js`. Run the following from `website/smnc/` with Python 3 and Pandoc installed, then refresh `index.html` in your browser.

```sh
python3 build.py
```

## GitHub Pages

To serve the page under an existing Pages site, copy the generated `index.html` into a `smnc/` subdirectory of the site's publishing folder. The page will be available at the site's address followed by `/smnc/`.

To serve it as the home page of a dedicated website repository, put `index.html` at the root of that repository's publishing branch and select that branch and **/(root)** under **Settings → Pages**. For a manual Actions deployment of this project's website folder, the repository includes [an example workflow](pages-workflow.yml.example). [GitHub Pages documentation](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site)

The project paper and its figures are available on arXiv. [Paper](https://arxiv.org/abs/2611.10860)
