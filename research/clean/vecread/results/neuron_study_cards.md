# Neuron-study cards on the shared concept scale (vecread, 2026-11-27)

Made by `cards_nets.py`. Each vector is read in its own network's dictionary. A pair is compared by the Spearman correlation of the two concept-score profiles over the entries kept in both networks.

## Objects

| Name | Network | Index |
|---|---|---|
| X | A | 184 |
| P95 | W95 | 174 |
| P90 | W50P | 90 |
| Y139 | W50R | 139 |

## Checks (written before the run)

| Check | Write (s4b0): 5th / median / 95th | Read (s3k): 5th / median / 95th |
|---|---|---|
| Known answer: X against itself in A | 1.0 | 1.0 |
| floor A W95 | -0.369 / 0.174 / 0.602 (n 1000) | -0.298 / 0.124 / 0.519 (n 1000) |
| floor A W50P | -0.363 / 0.16 / 0.624 (n 1000) | -0.399 / 0.053 / 0.476 (n 1000) |
| floor A W50R | -0.425 / 0.017 / 0.427 (n 1000) | -0.389 / 0.044 / 0.454 (n 1000) |
| floor A W5 | -0.474 / -0.025 / 0.417 (n 1000) | -0.383 / 0.065 / 0.493 (n 1000) |
| matched A W95 same channel | 0.914 / 0.969 / 0.99 (n 486) | 0.965 / 0.988 / 0.996 (n 486) |
| matched A W50P same channel | 0.145 / 0.633 / 0.867 (n 256) | 0.293 / 0.717 / 0.905 (n 256) |

## Pairs

Rank = where the second neuron falls when ALL neurons of its network are ranked against the first (1 = best match; chance median = half the count). Rank is the number to quote for one pair; the floors above are wide.

| Pair | Write Spearman | Write rank | Read Spearman | Read rank |
|---|---|---|---|---|
| X-P95 | 0.918 | 1 / 486 | 0.994 | 1 / 486 |
| X-P90 | 0.619 | 1 / 256 | 0.844 | 1 / 256 |
| X-Y139 | -0.292 | 223 / 256 | 0.638 | 3 / 256 |
| P95-P90 | 0.64 | 2 / 256 | 0.845 | 1 / 256 |
| P90-Y139 | -0.629 | 253 / 256 | 0.371 | 11 / 256 |

## X's best matches in each trained network (channel, Spearman; best first)

| Network | Write | Read |
|---|---|---|
| W95 | 174 (0.918), 226 (0.683), 144 (0.672), 98 (0.666), 197 (0.651) | 174 (0.994), 331 (0.707), 481 (0.701), 47 (0.691), 223 (0.685) |
| W50P | 90 (0.619), 206 (0.565), 228 (0.55), 147 (0.549), 152 (0.538) | 90 (0.844), 194 (0.692), 126 (0.644), 139 (0.63), 56 (0.62) |
| W50R | 187 (0.642), 138 (0.59), 54 (0.522), 162 (0.51), 208 (0.46) | 15 (0.735), 91 (0.67), 139 (0.638), 16 (0.589), 89 (0.561) |
| W5 | 9 (0.466), 15 (0.338), 19 (0.318), 10 (0.239), 4 (0.209) | 12 (0.61), 11 (0.561), 14 (0.521), 18 (0.403), 21 (0.343) |

## Cards

Nouns here are Broden concept names: a comparison scale, not a neuron reading (neuron jobs come from `research/clean/NEURON-CHECKLIST.md`).

### X write

**kind**: write

**metric**: raw

**score**: cosine

**up**

| concept | category | value |
|---|---|---|
| water tank | part | 0.192 |
| plastic-opaque | material | 0.168 |
| toilet | object | 0.165 |
| lid | part | 0.16 |
| metal | material | 0.145 |
| shade | part | 0.141 |
| bell | object | 0.139 |
| sink | object | 0.128 |

**down**

| concept | category | value |
|---|---|---|
| stage | object | -0.151 |
| wrinkled | texture | -0.145 |
| matted | texture | -0.141 |
| hair | part | -0.132 |
| trench | object | -0.126 |
| stratified | texture | -0.112 |
| marbled | texture | -0.109 |
| tail | part | -0.109 |

**decomposition**

| concept | category | value |
|---|---|---|
| water tank | part | 0.294 |
| house-s | scene | 0.14 |
| knitted | texture | 0.208 |
| wrinkled | texture | -0.206 |
| keyboard | part | -0.172 |

**leftover**: 0.867

**examples**

| concept | category | value |
|---|---|---|
| car | object | 0.027 |
| dog | object | 0.017 |
| head | part | 0.014 |
| muzzle | part | 0.013 |
| metal | material | 0.012 |

### X read

**kind**: read

**metric**: whitened

**score**: z vs random reads

**up**

| concept | category | value |
|---|---|---|
| knitted | texture | 4.641 |
| brick | material | 4.364 |
| skyscraper-s | scene | 4.341 |
| wallpaper | material | 4.157 |
| palm | object | 3.657 |
| plant | object | 3.548 |
| bridge-s | scene | 3.416 |
| skyscraper | object | 3.377 |

**down**

| concept | category | value |
|---|---|---|
| poolroom-home-s | scene | -4.253 |
| sink | object | -4.14 |
| conference_room-s | scene | -4.026 |
| swivel chair | object | -3.959 |
| galley-s | scene | -3.943 |
| table | object | -3.836 |
| garage-indoor-s | scene | -3.812 |
| car | object | -3.811 |

**decomposition**

| concept | category | value |
|---|---|---|
| table | object | -0.291 |
| car | object | -0.27 |
| bathroom-s | scene | -0.234 |
| horse | object | -0.174 |
| smeared | texture | -0.166 |

**leftover**: 0.71

**examples**

| concept | category | value |
|---|---|---|
| sky | object | 0.07 |
| blue-c | color | 0.042 |
| white-c | color | 0.019 |
| knitted | texture | 0.016 |
| woven | texture | 0.014 |

### P95 write

**kind**: write

**metric**: raw

**score**: cosine

**up**

| concept | category | value |
|---|---|---|
| water tank | part | 0.213 |
| plastic-opaque | material | 0.196 |
| toilet | object | 0.18 |
| lid | part | 0.164 |
| metal | material | 0.162 |
| perforated | texture | 0.146 |
| chequered | texture | 0.144 |
| bell | object | 0.143 |

**down**

| concept | category | value |
|---|---|---|
| hair | part | -0.193 |
| matted | texture | -0.182 |
| wrinkled | texture | -0.179 |
| smeared | texture | -0.156 |
| trench | object | -0.147 |
| forest-needleleaf-s | scene | -0.141 |
| marbled | texture | -0.139 |
| tail | part | -0.133 |

**decomposition**

| concept | category | value |
|---|---|---|
| water tank | part | 0.313 |
| wrinkled | texture | -0.242 |
| knitted | texture | 0.24 |
| childs_room-s | scene | -0.201 |
| hair | part | -0.162 |

**leftover**: 0.823

**examples**

| concept | category | value |
|---|---|---|
| car | object | 0.019 |
| perforated | texture | 0.012 |
| grey-c | color | 0.011 |
| bathroom-s | scene | 0.011 |
| metal | material | 0.011 |

### P95 read

**kind**: read

**metric**: whitened

**score**: z vs random reads

**up**

| concept | category | value |
|---|---|---|
| knitted | texture | 4.67 |
| skyscraper-s | scene | 4.381 |
| brick | material | 3.91 |
| wallpaper | material | 3.909 |
| bridge-s | scene | 3.58 |
| palm | object | 3.456 |
| house-s | scene | 3.303 |
| river-s / lake-natural-s | scene | 3.288 |

**down**

| concept | category | value |
|---|---|---|
| poolroom-home-s | scene | -4.077 |
| galley-s | scene | -3.938 |
| sink | object | -3.926 |
| garage-indoor-s | scene | -3.873 |
| cup | object | -3.869 |
| conference_room-s | scene | -3.846 |
| table | object | -3.841 |
| desk | object | -3.828 |

**decomposition**

| concept | category | value |
|---|---|---|
| table | object | -0.249 |
| sky | object | 0.334 |
| plant | object | 0.258 |
| brick | material | 0.207 |
| smeared | texture | -0.167 |

**leftover**: 0.679

**examples**

| concept | category | value |
|---|---|---|
| sky | object | 0.119 |
| blue-c | color | 0.059 |
| white-c | color | 0.032 |
| highway-s | scene | 0.018 |
| mountain_snowy-s | scene | 0.012 |

### P90 write

**kind**: write

**metric**: raw

**score**: cosine

**up**

| concept | category | value |
|---|---|---|
| water tank | part | 0.307 |
| toilet | object | 0.252 |
| countertop | object | 0.236 |
| coffee table | object | 0.236 |
| ottoman | object | 0.22 |
| sink | object | 0.218 |
| bathtub | object | 0.216 |
| office-s | scene | 0.214 |

**down**

| concept | category | value |
|---|---|---|
| stratified | texture | -0.224 |
| wrinkled | texture | -0.199 |
| matted | texture | -0.188 |
| tower-s | scene | -0.188 |
| brick | material | -0.182 |
| apartment_building-outdoor-s | scene | -0.178 |
| trade name | object | -0.172 |
| striped | texture | -0.169 |

**decomposition**

| concept | category | value |
|---|---|---|
| water tank | part | 0.42 |
| meshed | texture | 0.234 |
| market-outdoor-s | scene | 0.399 |
| frilly | texture | -0.235 |
| table football | object | -0.187 |

**leftover**: 0.728

**examples**

| concept | category | value |
|---|---|---|
| meshed | texture | 0.044 |
| perforated | texture | 0.039 |
| dotted | texture | 0.029 |
| person | object | 0.022 |
| polka-dotted | texture | 0.021 |

### P90 read

**kind**: read

**metric**: whitened

**score**: z vs random reads

**up**

| concept | category | value |
|---|---|---|
| woven | texture | 4.636 |
| knitted | texture | 4.361 |
| skyscraper-s | scene | 4.337 |
| skyscraper | object | 4.031 |
| brick | material | 3.929 |
| cradle | object | 3.673 |
| railing | object | 3.64 |
| crosshatched | texture | 3.455 |

**down**

| concept | category | value |
|---|---|---|
| sink | object | -3.791 |
| crystalline | texture | -3.754 |
| metal | material | -3.386 |
| water tank | part | -3.327 |
| dinette-vehicle-s | scene | -3.31 |
| galley-s | scene | -3.228 |
| toilet | object | -3.202 |
| bathtub | object | -3.168 |

**decomposition**

| concept | category | value |
|---|---|---|
| sink | object | -0.235 |
| railing | object | 0.335 |
| galley-s | scene | -0.251 |
| crystalline | texture | -0.266 |
| booth / partition | object | -0.206 |

**leftover**: 0.613

**examples**

| concept | category | value |
|---|---|---|
| meshed | texture | 0.058 |
| perforated | texture | 0.041 |
| woven | texture | 0.038 |
| grid | texture | 0.021 |
| skyscraper | object | 0.018 |

### Y139 write

**kind**: write

**metric**: raw

**score**: cosine

**up**

| concept | category | value |
|---|---|---|
| knitted | texture | 0.231 |
| ruins | object | 0.2 |
| perforated | texture | 0.184 |
| sheep | object | 0.169 |
| purple-c | color | 0.166 |
| forest-needleleaf-s | scene | 0.159 |
| skyscraper | object | 0.15 |
| tree | object | 0.148 |

**down**

| concept | category | value |
|---|---|---|
| museum-indoor-s | scene | -0.176 |
| garage-indoor-s | scene | -0.175 |
| smeared | texture | -0.166 |
| clothing_store-s | scene | -0.166 |
| playroom-s | scene | -0.149 |
| interlaced | texture | -0.14 |
| pool table | object | -0.136 |
| top | part | -0.135 |

**decomposition**

| concept | category | value |
|---|---|---|
| knitted | texture | 0.317 |
| perforated | texture | 0.259 |
| cobwebbed | texture | 0.281 |
| crosshatched | texture | -0.326 |
| ball | object | -0.241 |

**leftover**: 0.822

**examples**

| concept | category | value |
|---|---|---|
| dotted | texture | 0.081 |
| perforated | texture | 0.072 |
| meshed | texture | 0.056 |
| knitted | texture | 0.039 |
| grid | texture | 0.03 |

### Y139 read

**kind**: read

**metric**: whitened

**score**: z vs random reads

**up**

| concept | category | value |
|---|---|---|
| cloud | part | 2.977 |
| mountain_snowy-s | scene | 2.886 |
| knitted | texture | 2.859 |
| mountain-s | scene | 2.811 |
| waterfall | object | 2.66 |
| sky | object | 2.519 |
| mountain | object | 2.455 |
| bedclothes | object | 2.434 |

**down**

| concept | category | value |
|---|---|---|
| bus | object | -3.663 |
| car | object | -3.576 |
| slot machine | object | -3.522 |
| train | object | -3.509 |
| studded | texture | -3.462 |
| ashcan | object | -3.307 |
| pool table | object | -3.303 |
| bar-s | scene | -3.278 |

**decomposition**

| concept | category | value |
|---|---|---|
| bus | object | -0.269 |
| table | object | -0.283 |
| studded | texture | -0.189 |
| double door | object | -0.197 |
| bedclothes | object | 0.179 |

**leftover**: 0.691

**examples**

| concept | category | value |
|---|---|---|
| dotted | texture | 0.06 |
| perforated | texture | 0.024 |
| knitted | texture | 0.024 |
| pink-c | color | 0.021 |
| white-c | color | 0.021 |
