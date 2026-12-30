# Deploy on GitHub (without installing Git)

Recommended new repository name: **Intelligent-Fraud-Detection-System**.
Use a separate repository from NYC Urban Mobility.

1. Visit https://github.com/new. Choose your account, enter the suggested name,
   select Public for recruiter access, and create the repository. Initializing
   with a README makes the main branch available; replace that README with the
   provided one in the upload.
2. Extract the release ZIP. Open the inner intelligent-fraud-detection folder.
   Upload its contents using Add file > Upload files (drag the files and
   folders), not the ZIP itself or the enclosing folder.
3. Confirm README.md, backend, docs, reports, sql, src, tests and web exist at
   repository root. Check the hidden .github folder and .gitignore too. If the
   file picker hides dotfiles, enable hidden items in your file manager.
4. If .github did not upload, use Add file > Create new file and enter
   `.github/workflows/ci.yml` as the path. Open the local file, paste its
   contents, and commit. Repeat for `.github/workflows/pages.yml`.
   Upload .gitignore and .dockerignore similarly if missing.
5. Ensure the default branch is main. If you used another branch name,
   change the branch filters in both workflow files.
6. Settings > Pages > Build and deployment > Source > GitHub Actions.
7. Open Actions, choose Deploy fraud analytics dashboard > Run workflow on main.
   Wait for success and open the URL from the deployment summary.
   If an early run failed before enabling Pages, rerun after step 6.

Only web/dist is published. There is no GitHub-hosted API or database.
No data files, passwords, private results, .env or model weights should be uploaded.

GitHub's official documentation:
- https://docs.github.com/en/repositories/working-with-files/managing-files/adding-a-file-to-a-repository
- https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site
- https://docs.github.com/en/pages/getting-started-with-github-pages/using-custom-workflows-with-github-pages

The workflow definitions are included and local checks were run. Actual GitHub
CI and Pages deployment cannot be verified until the repository exists and is configured.
