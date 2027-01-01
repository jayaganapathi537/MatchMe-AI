# Third-party acknowledgements and licence boundaries

The root [LICENSE](LICENSE) covers only original project contributions
within the author's licensing authority. It does not relicense dependencies,
datasets, labels, photographs, pretrained/trained weights, fonts, icons or other
independently licensed assets. Their existing notices and permissions prevail.
Source availability does not imply permission to redistribute research material.

## Academic template

The README organization follows the supplied
[Saveetha reference repository](https://github.com/gowriganeshns/Miniproject), whose
repository carries GPL-3.0. Only its heading organization was consulted. No template
implementation, example prose, source code, images, placeholder metrics or unrelated
citations were imported. The project-specific text and diagrams were written for
this actual implementation.

## Research data and models

| Resource | Attribution / applicable published terms | Repository treatment |
| --- | --- | --- |
| FairFace | Kimmo Kärkkäinen and Jungseock Joo, WACV 2021; [official source](https://github.com/joojs/fairface), published image terms CC BY 4.0 | Images/annotations excluded; source terms remain distinct from label terms |
| FairFace source mirror | [HuggingFaceM4/FairFace](https://huggingface.co/datasets/HuggingFaceM4/FairFace), config 1.25, pinned revision in methodology | No image shards redistributed |
| Monk Skin Tone pseudo-labels | LITVA-HUB, [dataset card](https://huggingface.co/datasets/LITVA2006/monk-skin-tone-pseudolabels), CC BY-NC-SA 4.0 | Only FairFace configuration used in historical experiments; no individual label rows redistributed |
| STW | [Official repository](https://github.com/vitorpmh/STW), with source-specific rights and earlier eligibility notes | Historical investigations documented; no universal source licence inferred |
| MobileNetV3 / torchvision weights | Howard et al., ICCV 2019; [torchvision documentation](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_small.html) | Frozen derived weights and pretrained caches remain local; code licence grants no weight rights |
| Monk Skin Tone scale | [Ellis Monk / Google reference](https://skintone.google/) | Approximate screen references, not calibrated measurement or identity inference |

Historical changes include source-reference filtering, hash deduplication,
representative sampling, numerical features, derived reporting bins and model
fitting. Preserve attribution, change notices and applicable non-commercial and
share-alike requirements for any permitted distribution of adapted labels.
Whether a particular weight artifact is covered by adaptation terms requires a
separate rights assessment; none is distributed here. See the
[CC BY-NC-SA 4.0 terms](https://creativecommons.org/licenses/by-nc-sa/4.0/) and
[preparation notes](config/FAIRFACE_PSEUDOLABELS.md). Race, age and gender annotations
were not used as predictors/targets. No facial identification is performed.

## Editorial photography

Existing external Pexels images appear only as illustrative fashion photography,
including within interface screenshots. They are not analysed participants,
merchant stock or endorsements. They remain subject to the
[Pexels licence](https://www.pexels.com/license/) and are excluded from the project's
own licence. Screenshots show the surrounding academic application, not a stock
photo collection. Private user/research photographs are never included.

| Photographer | Existing credited asset |
| --- | --- |
| Darina Belonogova | [Neutral clothing group, 9167117](https://www.pexels.com/photo/group-of-women-in-neutral-colored-clothing-posing-in-studio-on-white-background-9167117/) |
| Michelle Leman | [Studio editorial, 6774289](https://www.pexels.com/photo/serious-stylish-diverse-women-in-studio-6774289/) |
| Ron Lach | [Wardrobe selection, 9594683](https://www.pexels.com/photo/fashion-woman-standing-shopping-9594683/) |
| Monstera Production | [Tailored clothing, 7691223](https://www.pexels.com/photo/multiracial-women-in-elegant-formal-outfits-7691223/) |
| Michelle Leman | [Pastel knitwear, 6774332](https://www.pexels.com/photo/smiling-diverse-women-in-trendy-outfits-and-with-makeup-6774332/) |
| magapls | [Beige dresses, 31649566](https://www.pexels.com/photo/elegant-fashion-portrait-of-two-women-in-beige-dresses-31649566/) |

Some historical credited assets are not displayed on the current Home page.
The original MM! favicon and fictional garment SVG illustrations are project
artwork. Fictional product names and INR prices do not represent real inventory.

## Software and fonts

The following direct-dependency notices were checked against the installed package
metadata and existing manifests. They do not replace the complete package licences
or bundled-component notices. No dependency, node_modules, virtual environment or
compiled distribution is copied into the repository by this submission.

| Components | Notice / licence family |
| --- | --- |
| React, React DOM, React Router, Vite and Vite plugins | MIT; retain upstream package notices |
| Lucide React icons | ISC; [upstream licence](https://github.com/lucide-icons/lucide/blob/main/LICENSE) |
| Playfair Display, Manrope via Fontsource | SIL Open Font License 1.1; [retained local notices](docs/licenses/README.md) |
| FastAPI, Pydantic | MIT |
| Uvicorn, HTTPX, scikit-learn, NumPy, pandas, joblib, psutil | BSD-family notices, including bundled components |
| OpenCV, MediaPipe, python-multipart | Apache-2.0 |
| Pillow | MIT-CMU / upstream Pillow notices |
| Matplotlib | Matplotlib licence agreement and included component notices |
| XGBoost, CatBoost, PyArrow | Apache-2.0 and included notices |
| PyTorch | Installed composite Apache/BSD/BSL/MIT expression; preserve all bundled notices |
| torchvision | BSD-family package notice; model/data provenance remains separate |

Installed versions are recorded by `requirements*.txt` and `frontend/package-lock.json`.
Dependencies can include additional third-party code; this summary is not a complete
transitive licence bill of materials or permission for a compiled commercial release.

Diagrams are original Graphviz DOT sources. SVG exports were rendered locally using
[@viz-js/viz](https://viz-js.com/) 3.32.0 (Graphviz WebAssembly) in temporary tooling;
no renderer code was embedded in application source. No Unslop/V3 implementation
is part of the restored application or this submission.
