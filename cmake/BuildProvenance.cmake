set(commit "")
set(dirty "null")

if(EXISTS "${source_dir}/.git")
    find_package(Git QUIET)
    if(Git_FOUND)
        execute_process(
            COMMAND "${GIT_EXECUTABLE}" rev-parse --verify HEAD
            WORKING_DIRECTORY "${source_dir}"
            RESULT_VARIABLE commit_result
            OUTPUT_VARIABLE commit
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET)
        execute_process(
            COMMAND "${GIT_EXECUTABLE}" status --porcelain=v1 --untracked-files=normal
            WORKING_DIRECTORY "${source_dir}"
            RESULT_VARIABLE status_result
            OUTPUT_VARIABLE status
            ERROR_QUIET)
        if("${commit_result}" STREQUAL "0" AND "${status_result}" STREQUAL "0")
            if(status STREQUAL "")
                set(dirty "false")
            else()
                set(dirty "true")
            endif()
        endif()
    endif()
elseif(EXISTS "${source_dir}/cmake/source-archive.txt")
    file(READ "${source_dir}/cmake/source-archive.txt" commit)
    string(STRIP "${commit}" commit)
    set(dirty "false")
endif()

string(LENGTH "${commit}" commit_length)
if(NOT commit MATCHES "^[0-9a-f]+$" OR
   (NOT commit_length EQUAL 40 AND NOT commit_length EQUAL 64))
    set(commit "")
    set(dirty "null")
endif()

file(CONFIGURE OUTPUT "${output}" CONTENT [=[
#pragma once

namespace pricer::build {
inline constexpr char commit[] = "@commit@";
inline constexpr char dirty_json[] = "@dirty@";
}  // namespace pricer::build
]=] @ONLY)
