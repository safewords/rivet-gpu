# rivet-gpu

What the GPU drivers and the codecs of
**[rivet](https://github.com/safewords/rivet-transcoder)** share. Imported as
`gpu`.

- **`gpu::Device`**: memory, copies, and kernels launched over a range of
  items. A codec (`rivet-av1`, `rivet-h26x`) works on a `Device`; a driver
  (`rivet-cuda`, `rivet-hip`, `rivet-opencl`) is one. Neither knows the other.
- **`gpu::HostDevice`**: a `Device` that runs the kernels on the CPU, in a
  scrambled order, so that a kernel whose items depend on each other fails a
  test and not only a card.
- **`gpu::driver`** (feature `driver`): what the drivers that run kernels
  share: a card's memory, the staging of copies, the pacing of launches. A
  driver fills in a table of calls.
- **`gpu::cards`** (feature `cards`, on by default): the machine's NVIDIA, AMD
  and Intel cards, how each is attached, and how busy it is; and the cards that
  are there and cannot be used, with the reason (`unusable_gpus`).

With `default-features = false` it is the `Device` alone and has no
dependencies.

[How the crates fit together](https://github.com/safewords/rivet-transcoder/blob/develop/docs/crates.md)

## Committing

Formatting, clippy (with its pedantic lints) and the tests are checked before
a commit, so that what is pushed has passed them. Turn the hook on once in
each clone:

```sh
git config core.hooksPath .githooks
```

It runs the commands in [`.githooks/checks`](.githooks/checks) when a commit
stages something they could judge, and refuses the commit at the first that
fails.
