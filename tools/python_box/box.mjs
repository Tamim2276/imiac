// A closed box: it runs Python code that an LLM has written.
//
// Deno starts this file and lets it read only this folder. It cannot write files, use the internet,
// see environment variables or start programs. Pyodide is Python inside the box.
//
// `src/whyfail/adapters/python_box.py` talks to it: one line of JSON in, one line of JSON out.

import { loadPyodide } from "./node_modules/pyodide/pyodide.mjs";

const here = import.meta.dirname;
const quiet = { messageCallback() {}, stdout() {}, stderr() {} };

const python = await loadPyodide({
  indexURL: `${here}/node_modules/pyodide/`,
  env: { HOME: "/home/box" },
  stdout() {},
  stderr() {},
});
await python.loadPackage(["numpy", "pandas", "scipy"], quiet);
python.runPython(Deno.readTextFileSync(`${here}/box.py`));
const answer = python.globals.get("answer");

const encoder = new TextEncoder();
function send(line) {
  let bytes = encoder.encode(`${line}\n`);
  while (bytes.length) bytes = bytes.subarray(Deno.stdout.writeSync(bytes));
}

let rest = "";
for await (const part of Deno.stdin.readable.pipeThrough(new TextDecoderStream())) {
  const lines = (rest + part).split("\n");
  rest = lines.pop();
  for (const line of lines) send(answer(line));
}
