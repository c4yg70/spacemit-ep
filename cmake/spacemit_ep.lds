VERS_1 {
global:
  CreateEpFactories;
  ReleaseEpFactory;
  extern "C++" {
    spacemit::epc::SpineEpcSinkScope::*;
    spacemit::epc::ActiveSpineEpcSink*;
  };
local:
  *;
};
