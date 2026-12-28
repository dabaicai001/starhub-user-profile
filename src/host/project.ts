import { existsSync, readFileSync, statSync } from 'node:fs'
import { basename, dirname, join, resolve } from 'node:path'
import { normalizeProject, projectOfCwd } from '../memory.ts'

/** One project resolution per session cwd; the host calls this on every step. */
const cache = new Map<string, string | undefined>()

/**
 * Resolve the workspace project of a session cwd. A git checkout resolves to
 * the repository root's directory name; a linked worktree resolves to its main
 * repository through the worktree gitdir/commondir, so a worktree and its main
 * checkout share one project. Directories outside git fall back to the cwd
 * basename. The result is cached because sessions resolve the same cwd often.
 * @param cwd - canonical working directory from the session header.
 * @returns the normalized project key, or undefined for an empty path/root.
 */
export function projectForCwd(cwd: string | undefined): string | undefined {
  if (typeof cwd !== 'string' || cwd.trim() === '') return undefined
  const resolved = resolve(cwd)
  const cacheKey = process.platform === 'win32' ? resolved.toLowerCase() : resolved
  if (cache.has(cacheKey)) return cache.get(cacheKey)
  const project = resolveExisting(cwd, resolved)
  cache.set(cacheKey, project)
  return project
}

function resolveExisting(original: string, resolved: string): string | undefined {
  if (!existsSync(resolved)) return projectOfCwd(original)
  let directory = resolved
  try {
    if (!statSync(directory).isDirectory()) directory = dirname(directory)
    for (let depth = 0; depth < 32; depth += 1) {
      const marker = join(directory, '.git')
      if (existsSync(marker)) {
        if (statSync(marker).isDirectory()) return normalizeProject(basename(directory))
        if (statSync(marker).isFile()) {
          const match = /^gitdir:\s*(.+?)\s*$/mu.exec(readFileSync(marker, 'utf8'))
          if (match?.[1] !== undefined) {
            let gitDirectory = resolve(directory, match[1])
            const common = join(gitDirectory, 'commondir')
            if (existsSync(common)) {
              const relative = readFileSync(common, 'utf8').trim()
              if (relative !== '') gitDirectory = resolve(gitDirectory, relative)
            }
            // A main checkout points at `<repo>/.git`; a worktree's commondir
            // resolves to that same `.git`. A submodule's gitdir is elsewhere,
            // so its own directory is the project root.
            const root = basename(gitDirectory) === '.git' ? dirname(gitDirectory) : directory
            return normalizeProject(basename(root))
          }
        }
      }
      const parent = dirname(directory)
      if (parent === directory) break
      directory = parent
    }
  } catch {
    // Unreadable paths fall back to the plain basename below.
  }
  return projectOfCwd(original)
}
