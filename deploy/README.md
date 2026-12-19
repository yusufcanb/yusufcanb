# Creative site: preview and publish

The profile repository is the source of truth. Edit only `site/` to change the website. The root profile README and the files it links to stay in place. The deployment repository, `yusufcanb/yusufcanb.github.io`, only needs the workflow.

## Preview a branch locally

From the checkout's root:

```sh
python3 -m http.server 8000 --bind 127.0.0.1 --directory site
```

Open <http://127.0.0.1:8000/>. Check the narrow layout and try the **Next palette** button with the keyboard. There are no build steps or dependencies.

## Publish later, after review and merge

1. Create the public `yusufcanb/yusufcanb.github.io` repository with a default branch.
2. Copy [`pages.yml`](./pages.yml) to `.github/workflows/pages.yml` on that repository's default branch. The copy here is a template, not an active workflow.
3. In the deployment repository's **Settings → Pages**, choose **GitHub Actions** as the source.
4. In that repository's **Actions** tab, run **Publish creative site**. The workflow takes `site/` from the profile repository's `master` branch, packages only that folder, and publishes it to <https://yusufcanb.github.io/>.
5. Open that URL and verify the stylesheet and palette control load. Run the same workflow again whenever a reviewed update should go live.

Do not change the profile repository's Pages settings for this setup. No dispatch or deployment happens when a PR is opened or merged here.

[GitHub Pages workflow documentation](https://docs.github.com/en/pages/getting-started-with-github-pages/using-custom-workflows-with-github-pages)
