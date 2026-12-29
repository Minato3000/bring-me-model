/** Points the built page's assets at the webview and limits it to the extension's own files. */
export function webviewHtml(html: string, base: string, source: string): string {
  const policy = ["default-src 'none'", `img-src ${source}`, `style-src ${source} 'unsafe-inline'`, `font-src ${source}`, `script-src ${source}`].join("; ");
  return html
    .replace(/ crossorigin/g, "")
    .replace(/(src|href)="\.\//g, `$1="${base}/`)
    .replace("<head>", `<head>\n    <meta http-equiv="Content-Security-Policy" content="${policy}">`);
}
