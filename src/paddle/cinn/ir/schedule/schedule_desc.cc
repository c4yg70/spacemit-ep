// Copyright (c) 2022 CINN Authors. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "paddle/cinn/ir/schedule/schedule_desc.h"

#include <utility>

namespace cinn {
namespace ir {

void ScheduleDesc::Append(Step&& step) { steps_.emplace_back(std::move(step)); }

void ScheduleDesc::Pop() {
  if (!steps_.empty()) {
    steps_.pop_back();
  }
}

ScheduleDesc ScheduleDesc::ForkAndUpdate(int step_idx,
                                         utils::Attribute decision,
                                         bool without_post_schedule) const {
  int n_valid_step = 0;
  if (!without_post_schedule) {
    n_valid_step = steps_.size();
  } else {
    for (const auto& step : steps_) {
      if (step.type != "TagPostSchedule") {
        ++n_valid_step;
      } else {
        break;
      }
    }
  }
  std::vector<ScheduleDesc::Step> new_steps(steps_.begin(),
                                            steps_.begin() + n_valid_step);
  new_steps[step_idx].attrs["decision"] = decision;
  return ScheduleDesc(std::move(new_steps));
}

}  // namespace ir
}  // namespace cinn
