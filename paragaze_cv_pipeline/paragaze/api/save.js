export const config = {
  api: {
    bodyParser: {
      sizeLimit: "25mb",
    },
  },
};

export default async function handler(req, res) {
  if (req.method !== "POST") {
    return res.status(405).json({ ok: false, error: "Method not allowed" });
  }
  const token = process.env.GITHUB_TOKEN;
  const repo = process.env.GITHUB_REPO || "khanoo15/Paragaze-Lab-Private";
  const branch = process.env.GITHUB_BRANCH || "main";
  if (!token) {
    return res.status(500).json({ ok: false, error: "GITHUB_TOKEN environment variable is not set in Vercel" });
  }

  try {
    const body = typeof req.body === "string" ? JSON.parse(req.body) : req.body;
    let pid = String(body.participant || "P01").replace(/[^a-zA-Z0-9_-]/g, "") || "P01";
    const framesCsv = String(body.framesCsv || "");
    const eventsCsv = String(body.eventsCsv || "");
    const metaObj = body.meta || {};

    const headers = {
      Authorization: `Bearer ${token}`,
      Accept: "application/vnd.github+json",
      "User-Agent": "ParaGaze-Vercel",
      "Content-Type": "application/json",
    };

    // 1. Check existing participant directories so we never overwrite an existing participant
    const dirRes = await fetch(
      `https://api.github.com/repos/${repo}/contents/paragaze_cv_pipeline/paragaze/data?ref=${branch}`,
      { headers }
    );
    if (dirRes.ok) {
      const items = await dirRes.json();
      if (Array.isArray(items)) {
        const existing = new Set(items.filter((x) => x.type === "dir").map((x) => x.name));
        if (existing.has(pid)) {
          let num = existing.size + 1;
          while (existing.has("P" + String(num).padStart(2, "0"))) num++;
          pid = "P" + String(num).padStart(2, "0");
          metaObj.participant = pid;
        }
      }
    }

    const metaJson = JSON.stringify(metaObj, null, 1);
    const basePath = `paragaze_cv_pipeline/paragaze/data/${pid}`;

    // 2. Get latest commit SHA on branch
    const refRes = await fetch(`https://api.github.com/repos/${repo}/git/ref/heads/${branch}`, { headers });
    if (!refRes.ok) {
      const errTxt = await refRes.text();
      return res.status(500).json({ ok: false, error: `GitHub ref error: ${errTxt}` });
    }
    const refData = await refRes.json();
    const latestCommitSha = refData.object.sha;

    const commitRes = await fetch(`https://api.github.com/repos/${repo}/git/commits/${latestCommitSha}`, { headers });
    const commitData = await commitRes.json();
    const baseTreeSha = commitData.tree.sha;

    // 3. Create blobs for frames.csv, events.csv, meta.json
    const createBlob = async (content) => {
      const bRes = await fetch(`https://api.github.com/repos/${repo}/git/blobs`, {
        method: "POST",
        headers,
        body: JSON.stringify({ content, encoding: "utf-8" }),
      });
      if (!bRes.ok) throw new Error(await bRes.text());
      const bData = await bRes.json();
      return bData.sha;
    };

    const [framesSha, eventsSha, metaSha] = await Promise.all([
      createBlob(framesCsv),
      createBlob(eventsCsv),
      createBlob(metaJson),
    ]);

    // 4. Create tree
    const treeRes = await fetch(`https://api.github.com/repos/${repo}/git/trees`, {
      method: "POST",
      headers,
      body: JSON.stringify({
        base_tree: baseTreeSha,
        tree: [
          { path: `${basePath}/frames.csv`, mode: "100644", type: "blob", sha: framesSha },
          { path: `${basePath}/events.csv`, mode: "100644", type: "blob", sha: eventsSha },
          { path: `${basePath}/meta.json`, mode: "100644", type: "blob", sha: metaSha },
        ],
      }),
    });
    if (!treeRes.ok) throw new Error(await treeRes.text());
    const treeData = await treeRes.json();

    // 5. Create commit
    const newCommitRes = await fetch(`https://api.github.com/repos/${repo}/git/commits`, {
      method: "POST",
      headers,
      body: JSON.stringify({
        message: `Save session data for ${pid} (${metaObj.ended_early ? "ended early" : "completed"})`,
        tree: treeData.sha,
        parents: [latestCommitSha],
      }),
    });
    if (!newCommitRes.ok) throw new Error(await newCommitRes.text());
    const newCommitData = await newCommitRes.json();

    // 6. Update branch ref
    const updateRefRes = await fetch(`https://api.github.com/repos/${repo}/git/refs/heads/${branch}`, {
      method: "PATCH",
      headers,
      body: JSON.stringify({ sha: newCommitData.sha, force: false }),
    });
    if (!updateRefRes.ok) throw new Error(await updateRefRes.text());

    return res.status(200).json({
      ok: true,
      participant: pid,
      path: `${repo}/${basePath}`,
      frames: metaObj.n_frames || 0,
      face_rate: metaObj.face_rate || 0,
    });
  } catch (err) {
    return res.status(500).json({ ok: false, error: String(err.message || err) });
  }
}
