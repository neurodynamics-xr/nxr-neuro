// Loaded into each test file's process (run.sh, through NODE_OPTIONS): at its exit the process states its own peak resident memory and how long it ran,
// so a job whose runner runs short of memory shows which file held what. Prints nothing in the runner's own process.
import { basename } from 'node:path';
if (process.env.NODE_TEST_CONTEXT) {
  const started = process.hrtime.bigint();
  const file = basename(process.argv[1] ?? 'node');   // the test file, or the script of a process a test started
  process.on('exit', () => {
    const peakMegabytes = Math.round(process.resourceUsage().maxRSS / 1024);   // maxRSS is in kilobytes on Linux and macOS alike
    const seconds = Number(process.hrtime.bigint() - started) / 1e9;
    process.stderr.write(`peak memory of ${file}: ${peakMegabytes} MB resident, ${seconds.toFixed(1)} s\n`);
  });
}
