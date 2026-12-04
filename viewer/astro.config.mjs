import { defineConfig } from "astro/config";

// GitHub Pages serves a project site at https://<user>.github.io/<repo>/, so pages live under /<repo>/.
// Override with BASE_PATH=/ for a user site or a custom domain.
export default defineConfig({
  base: process.env.BASE_PATH ?? "/CS621-GraphRag",
});
