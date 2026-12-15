// In-memory stand-in for node:fs. The worker downloads the model files and
// puts them here before the Redactor reads them by path.
const files = new Map();

export function putFile(path, bytes) {
  files.set(path, bytes);
}

export function existsSync(path) {
  return files.has(path);
}

export function readBytes(path) {
  const bytes = files.get(path);
  if (!bytes) throw new Error(`ENOENT: no such file, open '${path}'`);
  return bytes;
}

export function readFileSync(path, encoding) {
  const bytes = readBytes(path);
  return encoding ? new TextDecoder().decode(bytes) : bytes;
}

export default { existsSync, readFileSync };
