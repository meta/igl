/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <string>
#include <unordered_map>
#include <vector>
#include <igl/IGL.h>
#include <igl/NameHandle.h>

namespace iglu {
struct ManagedUniformBufferInfo {
  int index = -1;
  size_t length = 0;
  std::vector<igl::UniformDesc> uniforms;
  // Name of the GLSL uniform block these uniforms belong to, when they are backed by an interface
  // block (`uniform <blockName> { ... }`). On the OpenGL backend this lets bind() upload + bind the
  // block as a UBO when the linked program keeps it as a native block (GLSL ES 3.x), whose members
  // are not addressable via glGetUniformLocation(). Empty for plain (non-block) uniforms, in which
  // case bind() resolves each uniform individually as before.
  std::string blockName;
};

/// Rewrites `info` into the flattened form SPIRV-Cross produces for the OpenGL
/// backend: every member is renamed to `<uboBlockName>.<member>` and the block
/// name is recorded for the native-UBO bind fallback. Single owner of this
/// naming contract -- both ShaderCrossUniformBuffer and FilterNode's param
/// buffer route through here so the host names always agree byte-for-byte
/// with what glGetUniformLocation() resolves on the flattened GL path.
[[nodiscard]] ManagedUniformBufferInfo getSpirvCrossCompatibleManagedUniformBufferInfo(
    const std::string& uboBlockName,
    ManagedUniformBufferInfo info) noexcept;

class ManagedUniformBuffer {
 public:
  igl::Result result;
  // Mutating `uniformInfo.uniforms` after construction (renaming, reordering, adding, or
  // removing descriptors): lookups and the OpenGL per-uniform bind fallback refresh the
  // lookup table lazily when they detect a stale entry, so mutations take effect on the
  // next lookup or per-uniform bind without an explicit rebuild; buildUniformLUT()
  // refreshes eagerly. Additions and removals are detected in every build by size
  // compare; same-size renames, reorders, and replacements are detected in every
  // build by integer CRC compare against the descriptors' current names, with no
  // string comparison deciding a lookup (where IGL_DEBUG_ABORT_ENABLED is enabled,
  // a cached-name string comparison runs in addition on the lookup path, as in
  // NameHandle's CHECK_VALID_CRC). The OpenGL per-uniform bind fallback validates
  // the exact cached name in every build, since bind is not the per-lookup hot
  // path and pipeline reflection can fall back to an exact-name match. One
  // exception in every build: creating or
  // reordering duplicates (renaming a descriptor to a name already in use, or reordering
  // descriptors that share a name) cannot be reordered by lazy refresh, so call
  // buildUniformLUT() to restore first-wins resolution in those cases.
  ManagedUniformBufferInfo uniformInfo;
  ManagedUniformBuffer(igl::IDevice& device, const ManagedUniformBufferInfo& info);
  ~ManagedUniformBuffer();
  // This function takes a chunk of data and use it to update the value of uniform 'name'
  bool updateData(const igl::NameHandle& name, const void* data, size_t dataSize);
  // This function returns the expected data size for uniform with given name
  // If uniform has type UniformType::Float3, this function will return
  // 3 * sizeof(float) if elementStride is zero and return elementStride otherwise
  // if no uniform with given name exists, the function will return 0
  size_t getUniformDataSize(const igl::NameHandle& name);

  // return the type of the uniform
  // return igl::UniformType::Invalid if name invalid
  [[nodiscard]] igl::UniformType getUniformType(const igl::NameHandle& name) const;

  void bind(const igl::IDevice& device,
            const igl::IRenderPipelineState& pipelineState,
            igl::IRenderCommandEncoder& encoder);
  void bind(const igl::IDevice& device,
            const igl::IComputePipelineState& pipelineState,
            igl::IComputeCommandEncoder& encoder);

  void* getData();

  // Builds `uniformHandles_` and `uniformLUT_` from the current descriptors. The constructor
  // calls it with the descriptors as passed. Renames after construction are picked up lazily by
  // the next lookup; call this explicitly after renaming or reordering `uniformInfo.uniforms`
  // to keep that rebuild off the lookup path. It is required, not just an optimization, when a
  // mutation creates or reorders duplicate names (see `uniformInfo` above): lazy refresh cannot
  // change which duplicate wins.
  void buildUniformLUT();

  [[nodiscard]] int getIndex(const igl::NameHandle& name) const;

 private:
  // OpenGL only. When `uniformInfo.blockName` names a native uniform block in the linked program
  // (blockBindingPoint >= 0), uploads the packed block data to buffer_ and returns true so the
  // caller binds it as a UBO at blockBindingPoint. Returns false when there is no native block
  // (SPIRV-Cross flattened it to plain uniforms), in which case the caller binds per-uniform.
  bool bindOpenGLUniformBlock(int blockBindingPoint);
  size_t getUniformDataSizeInternal(igl::UniformDesc& uniform);
  // Regenerates uniformHandles_ and uniformLUT_ from the current descriptors. Const so
  // const lookups can refresh the cache lazily when descriptors were added or removed.
  void rebuildUniformLUT() const;
  void* data_ = nullptr;
  int length_ = 0;
  std::shared_ptr<igl::IBuffer> buffer_ = nullptr;
  // Parallel to uniformInfo.uniforms; precomputed in the constructor from the final
  // (already SPIRV-Cross-prefixed) uniform names so the lookup table's keys are never
  // re-derived per lookup. Staleness detection does recompute the resolved
  // descriptor's own name CRC per lookup (see uniformNameCrcs_ below); where
  // IGL_DEBUG_ABORT_ENABLED is enabled, the exact cached-name comparison can also
  // trigger a rebuild, including on an equal-CRC rename. Mutable so const lookups
  // can refresh the cache lazily (see rebuildUniformLUT()).
  mutable std::vector<igl::NameHandle> uniformHandles_;
  // Parallel to uniformHandles_; the CRC32 of each descriptor's name at rebuild
  // time. Lookups compare the resolved descriptor's current-name CRC against this
  // integer to detect a same-size rename, reorder, or replacement in every build,
  // with no string comparison deciding a lookup. Bind additionally validates the
  // exact cached name in every build (see the bind() loops).
  mutable std::vector<uint32_t> uniformNameCrcs_;
  // Keyed by uniform CRC (the same equality igl::NameHandle uses), so lookups never
  // invoke NameHandle key comparisons against possibly stale cached entries.
  mutable std::unique_ptr<std::unordered_map<uint32_t, size_t>> uniformLUT_ = nullptr;
#if IGL_PLATFORM_IOS_SIMULATOR
  /// If we're in the simulator we need to hold onto length so we can deallocate memory buffer
  /// properly.
  /// If this is non-zero implies that we used vm alloc to allocate the memory instead of malloc
  /// since we don't hold onto the device to be able to use in the destructor
  size_t vmAllocLength_ = 0;
#endif
  bool useBindBytes_ = false;
};
} // namespace iglu
