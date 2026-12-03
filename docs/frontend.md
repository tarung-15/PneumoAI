# React research workspace

The eight views cover overview, prediction, gallery, performance, comparison, methodology, about and limitations. The overview summarizes the published phase 10 study. Performance and comparison read measured results from Django. The gallery and prediction page read the server's approved sample catalog. Hash routes support browser history and direct links on static hosts.

## Run locally

Start the Django server on 127.0.0.1:8000 using the [API guide](api.md). In a second PowerShell window at the repository root run

~~~powershell
npm.cmd --prefix frontend ci
npm.cmd --prefix frontend run dev
~~~

Open the local address printed by Vite. The local proxy sends /api requests to Django. With the shipped empty sample catalog, the workspace offers evaluation results and explains that sample approval is pending. No image upload control is available.

For a production build, run

~~~powershell
npm.cmd --prefix frontend run build
npm.cmd --prefix frontend run preview
~~~

The static output is frontend/dist. A separately hosted frontend needs VITE_API_BASE_URL set to the HTTPS backend URL ending in /api **before the build**. Configure that frontend's origin in Django CORS_ALLOWED_ORIGINS. Rebuild after changing the URL. Never include secrets in Vite variables.

## Browser verification

With the private local research artifacts available, run from the repository root

~~~powershell
.\.venv\Scripts\python -m scripts.frontend_smoke
~~~

The harness serves the built files and Django together on loopback. It opens headless Edge, checks the eight views, the empty catalog, the narrow-screen menu and document width. It then installs a private validation fixture in a temporary catalog, checks the rendered score against the saved validation score, and verifies that the original, heatmap and overlay load. The repository's public catalog stays empty. For a compatible Chromium installation at another location, set BROWSER_BINARY to its executable path. Run the production build first if dist is missing.

## Implementation

src/main.jsx handles hash navigation, page titles, content and the overview outcome chart. Each square represents one test exam. src/api.js handles timeouts, cancellation, retries on user request and JSON errors. src/Workspace.jsx owns sample selection, progress and the educational report. src/Evaluation.jsx displays uncertainty intervals and model comparisons at the calibration-selected thresholds. The page uses the server's returned class and includes the operating threshold alongside the calibrated opacity score.

**Interview question.** How can the interface mislead someone even if inference is correct? Showing the opacity score as a clinical probability, applying a different cutoff in JavaScript, or presenting an old report after changing samples would change its meaning. The dashboard labels the score, uses the server decision and clears previous results when selection changes.

Local browser verification uses a same-origin server. HTTPS, cross-origin deployment, cloud cold starts and independent accessibility auditing require further verification.
