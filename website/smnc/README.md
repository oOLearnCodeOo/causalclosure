# SMNC research project website

A buildless English project page for *Structurally Separated DAG Learning with Multi-Scale Normalized Closure*, Shuai Feng and Hao Yan, Arizona State University.

## Preview

Open `index.html` directly (all runtime assets are relative and local), or run from this folder:

```sh
python3 -m http.server 8765 --bind 127.0.0.1
```

Then visit http://127.0.0.1:8765. No package installation, build, CDN, cookies, analytics, or external fonts are required.

## Contents

- `index.html`: research narrative, SVG pipeline, method, Sachs table and source links.
- `style.css`: responsive layout and reduced-motion support.
- `app.js`: linear/nonlinear six-step playback, factorization and induced-structure sliders, exact hard max-plus teaching explorer and manuscript result charts.
- `pages-workflow.yml.example`: optional, manual-only GitHub Pages deployment workflow.
- `VERIFICATION.md`: provenance, scientific qualifications and validation record.
- `.nojekyll`: static hosting marker.

The website deliberately distinguishes the explicit linear bounded-WG backbone from the nonlinear induced-structure model. Toy graphs are labeled; they are not reported learned graphs or training traces. Experiments were not rerun.

## Deploy to GitHub Pages

The repository is currently private. Decide which research content is ready to release before publishing a public website. Private-repository Pages availability depends on the GitHub plan; publishing a site does not make private paper/code links accessible. Keep the paper source link until a reviewed, public PDF URL exists. No repository visibility or Pages setting was changed by this task.

### Option A: dedicated public website repository

Create a separate repository for the reviewed website only; put this folder's contents at its root. In Settings → Pages, choose **Deploy from a branch**, the publishing branch and **/(root)**. The default URL is `https://oolearncodeoo.github.io/<site-repository>/`. Do not copy research data, credentials, or the entire private research repository.

### Option B: this research repository, using Actions

The proposed repository path is `website/smnc/` on branch `codex/smnc-project-page-20261109`.

1. Review the branch and decide whether to merge the website additions.
2. Copy `website/smnc/pages-workflow.yml.example` to `.github/workflows/smnc-pages.yml` on the default branch. It is an example file, so merely committing the website does not publish anything.
3. Set Settings → Pages → Source to **GitHub Actions**. Ensure the `github-pages` environment permits the selected publishing branch.
4. Run **Deploy SMNC website** manually under Actions. It packages only `website/smnc/` and publishes that folder at the repository's Pages root.
5. Use the URL reported by the successful deployment. With the default domain, the expected URL is `https://oolearncodeoo.github.io/causalclosure/`, not `/causalclosure/website/smnc/`.

A repository has one Pages site. If it already hosts one, integrate this page as a subdirectory of the existing deployment instead of replacing its artifact.

Official documentation: https://docs.github.com/en/pages/getting-started-with-github-pages/using-custom-workflows-with-github-pages

## Update the content

Change paper links in `app.js` (`sourceBase`) and publication/access notes in `index.html` only after checking the new release. The two result arrays are transcribed from the pinned manuscript's cue-free RAW d=100 table; retain means, sample standard deviations, protocol notes and metric definitions together. No acceptance claim or invented public PDF link is included.

All text is English. A partial translation switch was intentionally omitted to avoid mixing untranslated mathematical qualifications into a supposedly bilingual page.
