// Minimal node:path for the in-memory file system (POSIX separators only).
export function join(...parts) {
  return parts.filter(Boolean).join("/").replace(/\/{2,}/g, "/");
}
export function basename(p) {
  return p.slice(p.lastIndexOf("/") + 1);
}
export function dirname(p) {
  const i = p.lastIndexOf("/");
  return i <= 0 ? (i === 0 ? "/" : ".") : p.slice(0, i);
}
export function resolve(...parts) {
  return join(...parts);
}
export default { join, basename, dirname, resolve };
