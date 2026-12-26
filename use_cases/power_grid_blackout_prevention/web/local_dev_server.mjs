#!/usr/bin/env node
// Zero-dependency local preview server for marsgrid.ibbybenali.ai + /mcp (Node >= 18)
import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import worker from "./src/worker.js";

const __dir = path.dirname(fileURLToPath(import.meta.url));
const PUB = path.join(__dir, "public");
const PORT = Number(process.env.PORT || 8787);

const MIME = {
  ".html": "text/html; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".svg": "image/svg+xml",
  ".png": "image/png",
  ".pdf": "application/pdf",
};

const fakeAssets = {
  async fetch(req) {
    const u = new URL(req.url);
    let rel = u.pathname === "/" ? "/index.html" : u.pathname;
    if (!path.extname(rel) && fs.existsSync(path.join(PUB, rel + ".html"))) rel += ".html";
    // Allow browser to import /src/mars_swing_engine.js and /src/mars_swing_weights.js directly!
    const full = rel.startsWith("/src/")
      ? path.resolve(__dir, "." + rel)
      : path.resolve(PUB, "." + rel);
    if (!full.startsWith(__dir) || !fs.existsSync(full) || fs.statSync(full).isDirectory()) {
      return new Response("Not Found", { status: 404 });
    }
    const ext = path.extname(full);
    return new Response(fs.readFileSync(full), {
      status: 200,
      headers: { "Content-Type": MIME[ext] || "application/octet-stream" },
    });
  },
};

const server = http.createServer(async (req, res) => {
  const chunks = [];
  for await (const c of req) chunks.push(c);
  const body = chunks.length ? Buffer.concat(chunks) : undefined;
  const webReq = new Request(`http://127.0.0.1:${PORT}${req.url}`, {
    method: req.method,
    headers: req.headers,
    body: req.method === "GET" || req.method === "HEAD" ? undefined : body,
  });
  const webRes = await worker.fetch(webReq, { ASSETS: fakeAssets }, {});
  res.writeHead(webRes.status, Object.fromEntries(webRes.headers.entries()));
  const buf = Buffer.from(await webRes.arrayBuffer());
  res.end(buf);
});

server.listen(PORT, "127.0.0.1", () => {
  console.log(`marsgrid.ibbybenali.ai local preview -> http://127.0.0.1:${PORT}`);
  console.log(`Zero-AI-cost MCP endpoint           -> http://127.0.0.1:${PORT}/mcp`);
});
