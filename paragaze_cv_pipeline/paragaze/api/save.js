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
  const token = (process.env.GITHUB_TOKEN || "").trim();
  const repo = (process.env.GITHUB_REPO || "khanoo15/Paragaze-Lab-Private").trim();
  const branch = (process.env.GITHUB_BRANCH || "main").trim();
  if (!token) {
    return res.status(500).json({ ok: false, error: "GITHUB_TOKEN environment variable is not set in Vercel" });
  }

  try {
    const body = typeof req.body === "string" ? JSON.parse(req.body) : req.body || {};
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
    } else {
      const errTxt = await dirRes.text();
      return res.status(dirRes.status).json({
        ok: false,
        error: `Cannot access ${repo} (HTTP ${dirRes.status}): ${errTxt}`,
      });
    }

    const metaJson = JSON.stringify(metaObj, null, 1);
    const basePath = `paragaze_cv_pipeline/paragaze/data/${pid}`;

    // Helper to create or update a file via GitHub Contents API
    const putFile = async (relPath, textContent, message) => {
      const url = `https://api.github.com/repos/${repo}/contents/${relPath}`;
      const b64 = Buffer.from(textContent, "utf-8").toString("base64");
      const putRes = await fetch(url, {
        method: "PUT",
        headers,
        body: JSON.stringify({
          message,
          content: b64,
          branch,
        }),
      });
      if (!putRes.ok) {
        const t = await putRes.text();
        throw new Error(`PUT ${relPath} failed (${putRes.status}): ${t}`);
      }
    };

    // Save meta.json, events.csv, and frames.csv sequentially so GitHub creates a clean commit chain
    await putFile(`${basePath}/meta.json`, metaJson, `Save ${pid} meta.json`);
    await putFile(`${basePath}/events.csv`, eventsCsv, `Save ${pid} events.csv`);
    await putFile(`${basePath}/frames.csv`, framesCsv, `Save ${pid} frames.csv`);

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
