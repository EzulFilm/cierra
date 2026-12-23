# Cierra

Cierra is a small open-source language for colour grades. A grade is a text file that says what to change in a
picture. It can also say what has to stay as it was, and Cierra measures both.

![A red flower pot before the grade; turned blue by colour alone, which also turns a second pot blue; turned blue by
colour and place, which leaves the second pot as it was](docs/img/readme_checks.png)

The job here was to make the red pot blue and leave everything else alone. In [the program](examples/blue_pot.cierra)
those are two lines:
```
check pot_blue = change(at: pot, measure: warmth, by: -90..-20)
check rest_kept = keep(at: rest)
```

The first try, in the middle, picked the pot by its colour only. `cierra prove` says what went wrong and where:
```
PASS  pot_blue: warmth 20.54 -> -23.17 (-43.70; asked -90..-20)
FAIL  rest_kept: largest moved spot 7.70 % of the region (allowed 0.2), moved in all 7.75 % (allowed 1), moved = over 1 dE00; at x 77%-100%, y 32%-71%
NOTE  no check looks at 3.35 % of the picture
NOT PROVED
```

On the right the pot is picked by colour and place, and both checks pass. With `--out`, Cierra writes a proof file next
to the picture, and `cierra verify` repeats the measurement later and compares it with that file. You can also give
`prove` a before and an after picture from another program.

A pass means that these numbers hold. It doesn't mean that the picture looks good, and it doesn't say who made it or
when. Cierra measures the picture at about 480 pixels across. A change that averages out at that size isn't seen, however
large its area: fine stripes, grain, sharpening or smoothed skin, for example.

## Install

You need Python 3.12 or later.
```
git clone https://github.com/EzulFilm/cierra && cd cierra
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[images]"        # Pillow and tifffile, for PNG / JPEG / TIFF
```

## A first grade

Save this as `hello.cierra`:
```
cierra 0.1
name "hello"
input linear_rec709
output aces2(display: srgb)
node warm = printer_lights(red: 2, blue: -2)
node pop = cdl(slope: [1.05, 1.05, 1.05], sat: 1.1)
graph warm -> pop
```

Then check it, render it on a test frame, and compile it:
```
cierra check hello.cierra                                     # prints the canonical form
mkdir -p out                                                  # render won't create the folder
cierra render hello.cierra tests/data/frames/pens.npy out/pens.png
cierra dctl hello.cierra out/hello                            # -> out/hello/hello.dctl
cierra lut hello.cierra out/hello_lut                         # -> .cube and CLF files
```

A whole look works the same way. This one is [examples/bw_red_filter.cierra](examples/bw_red_filter.cierra), shown
without its comments:

![An ungraded photo, the graded photo, and the Cierra program that grades it](docs/img/readme_pipeline.png)

## What's in the repo

- **The language.** [docs/spec.md](docs/spec.md) is the specification, and [docs/authoring.md](docs/authoring.md)
  lists every op and mask with its parameters and defaults.
- **Examples.** [examples/](examples/) has 23 commented programs for ordinary jobs, and [looks/](looks/) has three
  longer ones.
- **A checker and a renderer.** `cierra check` reports every problem it finds, with line and column, and
  `cierra render` runs the program on an image, in NumPy on the CPU.
- **Checks and proof files.** `cierra prove` measures the `check` lines of a program, and `cierra verify` repeats that
  from the proof file. The rules are in [docs/spec.md](docs/spec.md), section 13.
- **Compile targets.** DCTL, LUT (.cube and CLF), ASC CDL, ACES AMF, a CUDA kernel and a WebGPU shader, all tested
  against the renderer. When a target can't hold an op, the compiler refuses and names the node.
- **Grading from written notes.** `cierra loop` writes the program from your notes with a language model (or, by
  default, a fixed set of rules). The model sees the notes and numbers about the frame, never the pixels.
- **A web playground.** [web/playground/](web/playground/) grades a frame live in your browser, with scopes. Start it
  with `python tools/playground_server.py`, then open http://127.0.0.1:8790/.
- **Tests.** [tests/](tests/) holds the suite; `make test` runs it with no network, GPU, API key or model.

More detail on all of this is in [docs/guide.md](docs/guide.md); changes are in [CHANGELOG.md](CHANGELOG.md).

## Licence

Copyright 2026 CIERRAEZUL LLC. Apache License 2.0; see [LICENSE](LICENSE) and [NOTICE](NOTICE). "Cierra" is a
name used by CIERRAEZUL LLC and is not licensed under the Apache License. The test photos are CC0 camera RAWs from
raw.pixls.us.

ACES and AMF are specifications of the Academy of Motion Picture Arts and Sciences. Cierra is not affiliated with or
endorsed by the Academy.
