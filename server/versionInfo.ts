import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const EXCLUDED_DIRS = new Set([
  "node_modules",
  "dist",
  "build",
  "out",
  "coverage",
  "tmp",
  "temp",
  "tests",
  ".git",
  ".hg",
  ".svn",
  ".vite",
  ".vite-temp",
  ".cache",
  ".turbo",
  ".next",
  ".nuxt",
  ".parcel-cache",
  ".svelte-kit",
  ".nyc_output",
  ".aistudio",
  ".idea",
  ".vscode",
]);

function isExcludedFile(name: string): boolean {
  if (
    name === ".DS_Store" ||
    name === "Thumbs.db" ||
    name === ".env" ||
    (name.startsWith(".env.") && name !== ".env.example")
  ) {
    return true;
  }

  if (
    name.endsWith(".log") ||
    name.endsWith(".tmp") ||
    name.endsWith(".temp") ||
    name.endsWith(".swp") ||
    name.endsWith(".swo") ||
    name.endsWith(".bak") ||
    name.endsWith("~") ||
    name.endsWith(".tsbuildinfo") ||
    name.endsWith(".pid") ||
    name.endsWith(".seed")
  ) {
    return true;
  }

  if (/^vite\.config\.(ts|js|mjs|cjs)\.timestamp-/.test(name)) {
    return true;
  }

  if (name.startsWith(".#") || (name.startsWith("#") && name.endsWith("#"))) {
    return true;
  }

  return false;
}

function compareCodePoints(a: string, b: string): number {
  if (a < b) return -1;
  if (a > b) return 1;
  return 0;
}

function isInsideNodeModules(dirPath: string): boolean {
  return dirPath.split(path.sep).includes("node_modules");
}

export function resolveProjectRoot(startDir?: string): string {
  const candidates: string[] = [];

  if (startDir) {
    candidates.push(path.resolve(startDir));
  } else {
    try {
      candidates.push(path.dirname(fileURLToPath(import.meta.url)));
    } catch {
      // Ignore if import.meta.url is not a file URL
    }
    candidates.push(process.cwd());
  }

  for (const base of candidates) {
    let current = base;
    while (true) {
      if (
        !isInsideNodeModules(current) &&
        fs.existsSync(path.join(current, "package.json"))
      ) {
        return current;
      }
      const parent = path.dirname(current);
      if (parent === current) {
        break;
      }
      current = parent;
    }
  }

  return process.cwd();
}

function collectSourceFiles(
  rootDir: string,
  currentDir: string,
  collected: string[],
): void {
  const entries = fs.readdirSync(currentDir, { withFileTypes: true });
  entries.sort((a, b) => compareCodePoints(a.name, b.name));

  for (const entry of entries) {
    if (entry.isSymbolicLink()) {
      continue;
    }

    const fullPath = path.join(currentDir, entry.name);
    if (entry.isDirectory()) {
      if (EXCLUDED_DIRS.has(entry.name)) {
        continue;
      }
      collectSourceFiles(rootDir, fullPath, collected);
    } else if (entry.isFile()) {
      if (isExcludedFile(entry.name)) {
        continue;
      }
      const relPosix = path.relative(rootDir, fullPath).split(path.sep).join("/");
      collected.push(relPosix);
    }
  }
}

export function computeBuildFingerprint(
  rootDir: string = resolveProjectRoot(),
): string {
  const resolvedRoot = path.resolve(rootDir);
  const relativeFiles: string[] = [];

  if (fs.existsSync(resolvedRoot)) {
    collectSourceFiles(resolvedRoot, resolvedRoot, relativeFiles);
  }

  relativeFiles.sort(compareCodePoints);

  const hash = crypto.createHash("sha256");
  for (const relPath of relativeFiles) {
    const fullPath = path.join(resolvedRoot, relPath);
    const content = fs.readFileSync(fullPath);
    hash.update(relPath, "utf8");
    hash.update("\0", "utf8");
    hash.update(String(content.byteLength), "utf8");
    hash.update("\0", "utf8");
    hash.update(content);
    hash.update("\0", "utf8");
  }

  return hash.digest("hex");
}

export const SERVER_BOOT_ID = computeBuildFingerprint();
export const SERVER_STARTED_AT = new Date().toISOString();

