// Saves one finished set to the project's private Vercel Blob store. proxy.js already requires the key.
import { put } from "@vercel/blob";
import data from "../../lib/classes.json";
import { bannedWords } from "../../lib/check";

const isText = (v, max) => typeof v === "string" && v.trim().length > 0 && v.length <= max;

export async function POST(req) {
  let body;
  try { body = await req.json(); } catch { return new Response("Not JSON", { status: 400 }); }
  const d = body?.descriptions;
  // Token length is checked in the browser and again by src/p2_kit.py.
  if (!isText(body?.writer, 60) || !data.classes.every((c) => isText(d?.[c.key], 300) && !bannedWords(d[c.key], c.banned).length))
    return new Response("Incomplete or invalid", { status: 400 });
  const clean = {
    writer: body.writer.trim(),
    submitted: new Date().toISOString(),
    descriptions: Object.fromEntries(data.classes.map((c) => [c.key, d[c.key].trim()])),
  };
  const slug = clean.writer.toLowerCase().replace(/[^a-z0-9]+/g, "_") || "writer";
  try {
    // The random suffix keeps every submission, so a second send never replaces the first.
    await put(`p2/${slug}.json`, JSON.stringify(clean, null, 1), { access: "private", addRandomSuffix: true, contentType: "application/json" });
  } catch (e) {
    console.error("Saving failed:", e);
    return new Response("Saving failed", { status: 502 });
  }
  return new Response("Saved", { status: 201 });
}
