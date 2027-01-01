# Editable system and research diagrams

These diagrams describe implemented source modules, not an authentication system,
cloud service or relational database. All use white backgrounds and black text,
lines and arrows. Source files are Graphviz DOT; SVG exports are embedded in the
root README. The sequence diagram shows the opted-in AI path; explicit manual mode
uses the manual worker without skin-tone model inference.

| Diagram | Editable source | SVG |
| --- | --- | --- |
| System architecture | [DOT](system-architecture.dot) | [SVG](system-architecture.svg) |
| Application workflow | [DOT](application-workflow.dot) | [SVG](application-workflow.svg) |
| Historical training | [DOT](ml-training-pipeline.dot) | [SVG](ml-training-pipeline.svg) |
| Live inference | [DOT](ml-inference-pipeline.dot) | [SVG](ml-inference-pipeline.svg) |
| Use cases | [DOT](use-cases.dot) | [SVG](use-cases.svg) |
| Data flow | [DOT](data-flow.dot) | [SVG](data-flow.svg) |
| Opt-in sequence | [DOT](sequence-diagram.dot) | [SVG](sequence-diagram.svg) |

With Graphviz installed, regenerate any figure using its exact source path:

```sh
dot -Tsvg docs/diagrams/system-architecture.dot -o docs/diagrams/system-architecture.svg
```

The submission exports were rendered locally using `@viz-js/viz` 3.32.0, a
Graphviz WebAssembly renderer, in isolated temporary tooling. No project dependency
was added. The [renderer documentation](https://viz-js.com/api/) describes
`instance()` and `renderString(source, {format: 'svg', engine: 'dot'})`.
Rendering/layout can differ with fonts or Graphviz versions; retain readable labels
and source/diagram consistency when regenerating. No participant data is embedded.
