export default async function handler(req, res) {
  const token = process.env.GITHUB_TOKEN;
  const repo = process.env.GITHUB_REPO || "khanoo15/Paragaze-Lab-Private";
  const branch = process.env.GITHUB_BRANCH || "main";
  let n = 3;
  let token_ok = false;
  let token_msg = "GITHUB_TOKEN is not set in Vercel Environment Variables";

  if (token) {
    try {
      const headers = {
        Authorization: `Bearer ${token}`,
        Accept: "application/vnd.github+json",
        "User-Agent": "ParaGaze-Vercel",
      };
      const repoRes = await fetch(`https://api.github.com/repos/${repo}`, { headers });
      if (repoRes.ok) {
        const repoData = await repoRes.json();
        const canPush = !!(repoData.permissions && repoData.permissions.push);
        token_ok = canPush;
        token_msg = canPush
          ? `Connected to ${repo} (Read & Write verified)`
          : `Token can read ${repo}, but lacks Write (Contents: Read and write) permission`;
      } else {
        token_msg = `GitHub API returned ${repoRes.status} for ${repo} (check token & repo permissions)`;
      }

      const r = await fetch(
        `https://api.github.com/repos/${repo}/contents/paragaze_cv_pipeline/paragaze/data?ref=${branch}`,
        { headers }
      );
      if (r.ok) {
        const items = await r.json();
        if (Array.isArray(items)) {
          n = items.filter((x) => x.type === "dir").length;
        }
      }
    } catch (e) {
      token_msg = `Error checking token: ${e.message || e}`;
    }
  }
  const pid = "P" + String(n + 1).padStart(2, "0");
  const group = n % 2 === 0 ? "A" : "B";
  const order = Math.floor(n / 2) % 2 === 0 ? ["reading", "planning"] : ["planning", "reading"];
  res.status(200).json({ participant: pid, group, order, demo: false, cloud: true, token_ok, token_msg });
}
