file(MAKE_DIRECTORY "${KIT_LIB}")
# Begin at the linker name to retain the complete SONAME symlink chain.
file(
  COPY "${CORE_LIBRARY}"
  DESTINATION "${KIT_LIB}"
  FOLLOW_SYMLINK_CHAIN)
