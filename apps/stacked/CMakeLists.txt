foreach(_name "test_concurrent_scf")
  add_executable(${_name} ${_name}.cpp)
  target_link_libraries(${_name} PRIVATE sirius_cxx)
endforeach()
