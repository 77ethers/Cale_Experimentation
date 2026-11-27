# Neuron-study cards on the shared concept scale (vecread, 2026-11-27)

Made by `cards_nets.py`. Each vector is read in its own network's dictionary. A pair is compared by the Spearman correlation of the two concept-score profiles over the entries kept in both networks.

## Objects

| Name | Network | Index |
|---|---|---|
| X | A | 184 |
| Z | v2 | 93 |
| P90 | W50P | 90 |
| Y139 | W50R | 139 |

Z = v2 node holding the A group [184, 300].

## Checks (written before the run)

| Check | Write (s4b0): 5th / median / 95th | Read (s3k): 5th / median / 95th |
|---|---|---|
| Known answer: X against itself in A | 1.0 | 1.0 |
| floor A v2 | -0.426 / -0.036 / 0.396 (n 1000) | -0.36 / 0.013 / 0.412 (n 1000) |
| floor A W50P | -0.363 / 0.16 / 0.624 (n 1000) | -0.365 / 0.073 / 0.507 (n 1000) |
| floor A W50R | -0.425 / 0.017 / 0.427 (n 1000) | -0.395 / 0.033 / 0.458 (n 1000) |
| matched A W50P same channel | 0.145 / 0.633 / 0.867 (n 256) | 0.293 / 0.717 / 0.905 (n 256) |
| matched A v2 single nodes | -0.22 / 0.169 / 0.604 (n 107) | -0.046 / 0.369 / 0.708 (n 107) |

## Pairs

Rank = where the second neuron falls when ALL neurons of its network are ranked against the first (1 = best match; chance median = half the count). Rank is the number to quote for one pair; the floors above are wide.

| Pair | Write Spearman | Write rank | Read Spearman | Read rank |
|---|---|---|---|---|
| X-Z | -0.035 | 100 / 256 | 0.563 | 3 / 256 |
| X-P90 | 0.619 | 1 / 256 | 0.844 | 1 / 256 |
| Z-P90 | -0.36 | 224 / 256 | 0.317 | 59 / 256 |
| X-Y139 | -0.292 | 223 / 256 | 0.638 | 3 / 256 |
| P90-Y139 | -0.629 | 253 / 256 | 0.371 | 11 / 256 |
| Z-Y139 | 0.412 | 14 / 256 | 0.719 | 1 / 256 |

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

### Z write

**kind**: write

**metric**: raw

**score**: cosine

**up**

| concept | category | value |
|---|---|---|
| crosshatched | texture | 0.487 |
| skyscraper-s | scene | 0.442 |
| skyscraper | object | 0.39 |
| grey-c | color | 0.383 |
| plastic-opaque | material | 0.328 |
| water | object | 0.315 |
| wallpaper | material | 0.308 |
| water tower | object | 0.298 |

**down**

| concept | category | value |
|---|---|---|
| bar-s | scene | -0.436 |
| casino-indoor-s | scene | -0.42 |
| airport_terminal-s | scene | -0.385 |
| stage | object | -0.364 |
| poolroom-home-s | scene | -0.362 |
| car | object | -0.343 |
| conference_room-s | scene | -0.331 |
| slot machine | object | -0.326 |

**decomposition**

| concept | category | value |
|---|---|---|
| crosshatched | texture | 0.677 |
| poolroom-home-s | scene | -0.477 |
| grid | texture | -0.306 |
| stern | part | 0.33 |
| striped | texture | -0.238 |

**leftover**: 0.414

**examples**

| concept | category | value |
|---|---|---|
| skyscraper-s | scene | 0.034 |
| skyscraper | object | 0.022 |
| white-c | color | 0.021 |
| crosshatched | texture | 0.02 |
| blue-c | color | 0.019 |

### Z read

**kind**: read

**metric**: whitened

**score**: z vs random reads

**up**

| concept | category | value |
|---|---|---|
| crosshatched | texture | 3.124 |
| grey-c | color | 2.694 |
| skyscraper-s | scene | 2.511 |
| water | object | 2.32 |
| snow | object | 2.167 |
| brick | material | 1.913 |
| arrival_gate-outdoor-s | scene | 1.81 |
| lacelike | texture | 1.767 |

**down**

| concept | category | value |
|---|---|---|
| stage | object | -3.551 |
| poolroom-home-s | scene | -2.994 |
| pool table | object | -2.891 |
| car | object | -2.649 |
| arcade machine | object | -2.559 |
| bar-s | scene | -2.548 |
| bottle | object | -2.489 |
| airport_terminal-s | scene | -2.486 |

**decomposition**

| concept | category | value |
|---|---|---|
| painted | material | 0.275 |
| poolroom-home-s | scene | -0.17 |
| tile | material | 0.138 |
| snow | object | 0.153 |
| crosshatched | texture | 0.14 |

**leftover**: 0.817

**examples**

| concept | category | value |
|---|---|---|
| grass | object | 0.024 |
| green-c | color | 0.022 |
| ground | object | 0.016 |
| yellow-c | color | 0.015 |
| water | object | 0.015 |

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
