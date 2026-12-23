"use client";
import { useEffect, useState } from "react";
import data from "../lib/classes.json";
import { bannedWords, countTokens, parseMerges } from "../lib/check";

const { classes, maxTokens } = data;
const STORE = "p2-draft";

export default function Page() {
  const [draft, setDraft] = useState(null); // null until the saved draft is read
  const [ranks, setRanks] = useState(null);
  const [loadError, setLoadError] = useState(false);
  const [step, setStep] = useState(-1); // -1 instructions, 0..n-1 classes, n review
  const [status, setStatus] = useState("");
  const [sending, setSending] = useState(false);

  useEffect(() => {
    let saved = null;
    try { saved = JSON.parse(localStorage.getItem(STORE)); } catch {}
    setDraft(saved ?? { writer: "", descriptions: {} });
    fetch("/merges.txt").then((r) => { if (!r.ok) throw r; return r.text(); })
      .then((t) => setRanks(parseMerges(t))).catch(() => setLoadError(true));
  }, []);
  useEffect(() => {
    if (draft) try { localStorage.setItem(STORE, JSON.stringify(draft)); } catch {}
  }, [draft]);
  useEffect(() => { window.scrollTo(0, 0); }, [step]); // braces: scrollTo returns a promise in new Chrome

  if (loadError) return <main className="narrow"><p role="alert">The page did not load fully. Check your connection and refresh.</p></main>;
  if (!draft || !ranks) return <main className="narrow"><p>Loading…</p></main>;

  const text = (c) => draft.descriptions[c.key] ?? "";
  const problems = (c) => {
    const t = text(c).trim(), used = bannedWords(t, c.banned), n = countTokens(t, ranks);
    return [
      !t && "Not written yet.",
      n > maxTokens && `Too long: ${n} of ${maxTokens} units. Remove a word or two.`,
      used.length > 0 && `Remove the name: ${used.join(", ")}.`,
    ].filter(Boolean);
  };
  const done = classes.filter((c) => problems(c).length === 0).length;
  const output = () => JSON.stringify({
    writer: draft.writer.trim(),
    descriptions: Object.fromEntries(classes.map((c) => [c.key, text(c).trim()])),
  }, null, 1);
  const download = () => {
    const url = URL.createObjectURL(new Blob([output()], { type: "application/json" }));
    const a = document.createElement("a");
    a.href = url;
    a.download = `${draft.writer.trim().toLowerCase().replace(/[^a-z0-9]+/g, "_") || "writer"}.json`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  };
  const send = async () => {
    setSending(true);
    setStatus("Sending…");
    const ok = await fetch("/submit", { method: "POST", headers: { "Content-Type": "application/json" }, body: output() })
      .then((res) => res.ok, () => false);
    setStatus(ok ? "Sent. Thank you, you can close this page."
      : "Sending didn't work. Your writing is still saved here. Try again, or download the file and send it to Tasneem.");
    setSending(false);
  };

  if (step === -1) return (
    <main className="narrow">
      <h1>Describe the vehicle without naming it</h1>
      <p>You will see {classes.length} kinds of object, mostly vehicles from Bangladesh. For each one, look at the pictures and write one short English description of what it looks like. A computer will then try to find it using only your words.</p>
      <section className="example" aria-labelledby="ex">
        <h2 id="ex">Example: helicopter</h2>
        <p className="good"><b>Good</b> small aircraft with a glass cockpit and large spinning top blades</p>
        <p className="bad"><b>Not allowed</b> a helicopter flying in the sky <span>It uses the name.</span></p>
        <p className="bad"><b>Not useful</b> very fast and used to rescue people <span>It doesn't say what it looks like.</span></p>
      </section>
      <h2>What to write</h2>
      <ul>
        <li>About 10 words: size, number of wheels, body shape, open or closed sides, roof, usual colour.</li>
        <li>Describe what most of the pictures share, not one picture.</li>
        <li>No vehicle names, nicknames or brands.</li>
        <li>Work alone. Please don't use ChatGPT, other AI tools or web searches.</li>
        <li>Please don't save or share the pictures. They are for this research only.</li>
      </ul>
      <label htmlFor="writer">Your first name</label>
      <input id="writer" value={draft.writer} autoComplete="given-name" onChange={(e) => setDraft({ ...draft, writer: e.target.value })} />
      <button className="primary" disabled={!draft.writer.trim()} onClick={() => setStep(0)}>{done ? "Continue" : "Start"}</button>
      <p className="hint">Your writing is saved in this browser, so you can close the page and come back on the same device.</p>
    </main>
  );

  const nav = (
    <nav aria-label="Objects">
      {classes.map((c, i) => (
        <button key={c.key} aria-label={`${c.key}${problems(c).length ? "" : ", done"}`} aria-current={i === step ? "step" : undefined}
          className={problems(c).length ? "" : "done"} onClick={() => setStep(i)}>{i + 1}</button>
      ))}
      <button className="wide" aria-current={step === classes.length ? "step" : undefined} onClick={() => { setStatus(""); setStep(classes.length); }}>Finish</button>
    </nav>
  );

  if (step === classes.length) return (
    <main className="narrow">
      {nav}
      <h1>{done === classes.length ? "All done, thank you" : `${classes.length - done} left to fix`}</h1>
      <ol className="review">
        {classes.map((c, i) => (
          <li key={c.key}>
            <button className="link" onClick={() => setStep(i)}>{c.key}</button>
            <p>{text(c)}</p>
            {problems(c).map((p) => <p className="problem" key={p}>{p}</p>)}
          </li>
        ))}
      </ol>
      <div className="row">
        <button className="primary" disabled={sending || done < classes.length || !draft.writer.trim()} onClick={send}>Send to Tasneem</button>
        <button disabled={done < classes.length || !draft.writer.trim()} onClick={download}>Download a copy</button>
      </div>
      <p role="status">{status}</p>
    </main>
  );

  const c = classes[step], issues = problems(c), n = countTokens(text(c), ranks);
  return (
    <main>
      {nav}
      <div className="work">
        <section className="panel">
          <h1>{c.key}</h1>
          {c.note && <p>{c.note}</p>}
          <label htmlFor="desc">What does it look like?</label>
          <textarea id="desc" key={c.key} rows={3} value={text(c)} aria-describedby="status"
            onChange={(e) => setDraft({ ...draft, descriptions: { ...draft.descriptions, [c.key]: e.target.value.replace(/\n/g, " ") } })} />
          <div id="status" aria-live="polite">
            <p className="hint">Length {n} of {maxTokens}</p>
            {text(c).trim() && (issues.length ? issues.map((p) => <p className="problem" key={p}>{p}</p>) : <p className="ok">Looks fine.</p>)}
          </div>
          <p className="hint">Don't use: {c.banned.join(", ")}, or any other vehicle name.</p>
          <div className="row">
            <button onClick={() => setStep(step - 1)}>Back</button>
            <button className="primary" onClick={() => { setStatus(""); setStep(step + 1); }}>{step === classes.length - 1 ? "Finish" : "Next"}</button>
          </div>
        </section>
        <section className="pictures" aria-label="Pictures">
          {c.images.map((src, i) => <img key={src} src={src} alt={`${c.key}, picture ${i + 1}`} />)}
        </section>
      </div>
    </main>
  );
}
