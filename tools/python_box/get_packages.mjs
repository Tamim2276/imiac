// Downloads numpy, pandas and scipy for the box, and compares each file with the fingerprint in
// the list of Pyodide. After this, the box needs no internet, and gets none.
//
//     cd tools/python_box
//     npm ci --ignore-scripts
//     npm run packages

import { createHash } from "node:crypto";
import { existsSync, readFileSync, writeFileSync } from "node:fs";

const WANTED = ["numpy", "pandas", "scipy"];
const home = new URL("./node_modules/pyodide/", import.meta.url);
const read = (name) => JSON.parse(readFileSync(new URL(name, home), "utf-8"));
const list = read("pyodide-lock.json").packages;
const source = `https://cdn.jsdelivr.net/pyodide/v${read("package.json").version}/full/`;

const needed = new Set();
const add = (name) => {
  if (needed.has(name)) return;
  needed.add(name);
  list[name].depends.forEach(add);
};
WANTED.forEach(add);

const isRight = (bytes, name) =>
  createHash("sha256").update(bytes).digest("hex") === list[name].sha256;

for (const name of needed) {
  const file = list[name].file_name;
  const path = new URL(file, home);
  if (existsSync(path) && isRight(readFileSync(path), name)) {
    console.log(`have  ${file}`);
    continue;
  }
  const reply = await fetch(source + file);
  if (!reply.ok) throw new Error(`${file}: error ${reply.status}`);
  const bytes = Buffer.from(await reply.arrayBuffer());
  if (!isRight(bytes, name)) throw new Error(`${file} has a wrong fingerprint`);
  writeFileSync(path, bytes);
  console.log(`new   ${file}`);
}
