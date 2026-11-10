export default async function handler(req, res) {
  const token = process.env.GITHUB_TOKEN;
  const repo = process.env.GITHUB_REPO || "khanoo15/Paragaze-Lab-Private";
  const branch = process.env.GITHUB_BRANCH || "main";
  let n = 3;
  if (token) {
    try {
      const r = await fetch(
        `https://api.github.com/repos/${repo}/contents/paragaze_cv_pipeline/paragaze/data?ref=${branch}`,
        {
          headers: {
            Authorization: `Bearer ${token}`,
            Accept: "application/vnd.github+json",
            "User-Agent": "ParaGaze-Vercel",
          },
        }
      );
      if (r.ok) {
        const items = await r.json();
        if (Array.isArray(items)) {
          n = items.filter((x) => x.type === "dir").length;
        }
      }
    } catch (e) {}
  }
  const pid = "P" + String(n + 1).padStart(2, "0");
  const group = n % 2 === 0 ? "A" : "B";
  const order = Math.floor(n / 2) % 2 === 0 ? ["reading", "planning"] : ["planning", "reading"];
  res.status(200).json({ participant: pid, group, order, demo: false, cloud: true });
}
