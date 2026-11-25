Third-Party Notices
====================

SpacemiT-EP is distributed primarily under the MIT License (see LICENSE at the
repository root). It also contains code derived from third-party projects whose
licenses differ. This file records those components and the scope of each.

The full text of every license referenced here is available in the LICENSES/
directory.


------------------------------------------------------------------------------
1. PaddlePaddle
------------------------------------------------------------------------------

Copyright (c) 2016-2025 PaddlePaddle Authors. All Rights Reserved.

Upstream:  https://github.com/PaddlePaddle/Paddle
License:   Apache License, Version 2.0 (see LICENSES/Apache-2.0.txt)

SpacemiT-EP includes source code derived from PaddlePaddle, primarily from the
PIR (Paddle IR), CINN compiler and Phi operator infrastructure. These files
retain their original PaddlePaddle copyright headers and are distributed under
the Apache License, Version 2.0.

Scope
-----

The affected code lives under src/paddle/. For every file in that tree, the
authoritative statement of its license is the copyright header at the top of
the file itself:

  * A file carrying a "PaddlePaddle Authors" copyright header is derived from
    PaddlePaddle and is licensed under Apache-2.0.

  * A file with no third-party copyright header is original SpacemiT work and
    is licensed under the MIT License, notwithstanding its location under
    src/paddle/.

At the time of writing this notice, the distribution of files under
src/paddle/ is:

    Copyright header present       Files
    ----------------------------  -------
    PaddlePaddle Authors              914
    CINN Authors                      379
    SpacemiT Authors                    4
    NVIDIA                              2
    none of the above                 267
    ----------------------------  -------
    Total source files               1564

Note that PaddlePaddle Authors and CINN Authors never appear in the same file,
but either may coexist with a Boost Software License 1.0 notice (see section 3
below). The counts are indicative and may drift as the tree evolves. The
per-file copyright header is the binding statement; regenerate the table from
the tree rather than trusting this snapshot.

Modifications
-------------

SpacemiT has modified portions of the PaddlePaddle-derived code. Per section
4(b) of the Apache License 2.0, such files are required to carry prominent
notices stating that they were changed. Where a file was modified, the change
notice is recorded either in the file's header or in the commit history of this
repository. Files that were copied verbatim retain their original headers
unchanged.

The principal classes of modification are: decoupling from the upstream build
system, replacement of upstream dependencies with internal equivalents, removal
of unused subsystems, and adaptation to the SpacemiT RISC-V target and the
SpacemiT-EP runtime interfaces.


------------------------------------------------------------------------------
2. CINN
------------------------------------------------------------------------------

Copyright (c) 2021-2025 CINN Authors. All Rights Reserved.

Upstream:  https://github.com/PaddlePaddle/CINN
License:   Apache License, Version 2.0 (see LICENSES/Apache-2.0.txt)

CINN was developed as a standalone project before being merged into the
PaddlePaddle repository. Files that carry a "CINN Authors" copyright header
predate that merge and retain the CINN attribution. They are licensed under
Apache-2.0 on the same terms as the PaddlePaddle-derived files in section 1.


------------------------------------------------------------------------------
3. Boost-derived utilities
------------------------------------------------------------------------------

License:   Boost Software License 1.0 (see LICENSES/BSL-1.0.txt)

Several utility headers were adapted from Boost and from Boost-licensed
single-header libraries. These carry both a PaddlePaddle (or SpacemiT) header
and a Boost Software License notice; the effective SPDX identifier for such a
file is `MIT AND BSL-1.0`, or `Apache-2.0 AND BSL-1.0` where the Paddle header
is present.

    File                                            Upstream
    ----------------------------------------------  ----------------------
    src/paddle/utils/any.h                          boost/any.hpp 1.41.0
    src/paddle/utils/none.h                         boost/none.hpp 1.41.0
    src/paddle/utils/optional.h                     boost/optional 1.41.0
    src/paddle/utils/tribool.h                      boost/logic/tribool 1.41.0
    src/paddle/utils/blank.h                        boost/blank.hpp 1.41.0
    src/paddle/utils/variant.h                      mpark/variant 1.4.0
    src/paddle/utils/span.h                         tcbrindle/span
    src/paddle/utils/flat_hash_map.h                skarupke/flat_hash_map
    src/paddle/utils/string/tinyformat/tinyformat.h tinyformat

`tinyformat` is by Chris Foster and distributed under the Boost Software
License; it is not a Boost project, so its copyright line names the author
rather than "the Boost authors".

The Boost Software License permits this recombination and requires only that
the copyright notices and the license statement be retained, which the
original file headers continue to do.


------------------------------------------------------------------------------
4. DLPack
------------------------------------------------------------------------------

Copyright (c) 2017 by Contributors

Upstream:  https://github.com/dmlc/dlpack
License:   Apache License, Version 2.0 (see LICENSES/Apache-2.0.txt)
Version:   pinned in cmake/deps.txt

DLPack is consumed as a build-time dependency (header-only) and is not
vendored into this repository. Its headers are installed alongside the public
SpacemiT-EP headers so that consumers of the ABI can compile against them; see
include/dlpack/ in an installed tree.


------------------------------------------------------------------------------
5. ONNX Runtime
------------------------------------------------------------------------------

Copyright (c) Microsoft Corporation. All rights reserved.

Upstream:  https://github.com/microsoft/onnxruntime
License:   MIT
Version:   pinned in cmake/deps.txt

ONNX Runtime is consumed as a prebuilt SDK archive (configured in
cmake/deps.txt, or supplied via ONNXRUNTIME_INSTALL_DIR) and is not vendored
into this repository.


------------------------------------------------------------------------------
Contact
------------------------------------------------------------------------------

Questions about licensing or third-party code in this repository should be
directed to SpacemiT Co., Ltd.
