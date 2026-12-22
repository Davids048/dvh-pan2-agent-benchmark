/** Run the PAN world-model harness package and bundle tests with source-level resolution of workspace packages. */
import tsconfigPaths from 'vite-tsconfig-paths'
import { defineConfig } from 'vitest/config'
import { standardDecoratorPlugin } from '../../vitest.shared.ts'

export default defineConfig({
  plugins: [standardDecoratorPlugin(), tsconfigPaths({ projects: ['../../tsconfig.base.json'] })],
  test: {
    include: ['*/tests/**/*.spec.{ts,tsx}', '../bundle/pan/tests/**/*.spec.{ts,tsx}'],
    testTimeout: 60_000,
  },
})
