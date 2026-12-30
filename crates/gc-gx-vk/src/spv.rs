//! Pure-Rust SPIR-V 1.3 binary emitter and structural validator (zero C/C++
//! `glslang`/`shaderc` dependencies).
//!
//! Emits Vulkan 1.1 compatible SPIR-V 1.3 (`0x0001_0300`) modules obeying
//! strict Khronos logical layout and structured control-flow rules so emitted
//! shaders pass `spirv-val --target-env vulkan1.1` and run natively on desktop
//! Vulkan and MoltenVK.

use std::collections::HashMap;

/// SPIR-V magic number (`0x0723_0203`).
pub const SPIRV_MAGIC: u32 = 0x0723_0203;

/// SPIR-V 1.3 version word (`0x0001_0300`, baseline for Vulkan 1.1).
pub const SPIRV_VERSION_1_3: u32 = 0x0001_0300;

/// SPIR-V opcodes used by Flipper GX graphics and compute shaders.
#[allow(dead_code)]
pub mod op {
    /// `OpCapability`
    pub const CAPABILITY: u16 = 17;
    /// `OpExtInstImport`
    pub const EXT_INST_IMPORT: u16 = 11;
    /// `OpExtInst`
    pub const EXT_INST: u16 = 12;
    /// `OpMemoryModel`
    pub const MEMORY_MODEL: u16 = 14;
    /// `OpEntryPoint`
    pub const ENTRY_POINT: u16 = 15;
    /// `OpExecutionMode`
    pub const EXECUTION_MODE: u16 = 16;
    /// `OpTypeVoid`
    pub const TYPE_VOID: u16 = 19;
    /// `OpTypeBool`
    pub const TYPE_BOOL: u16 = 20;
    /// `OpTypeInt`
    pub const TYPE_INT: u16 = 21;
    /// `OpTypeFloat`
    pub const TYPE_FLOAT: u16 = 22;
    /// `OpTypeVector`
    pub const TYPE_VECTOR: u16 = 23;
    /// `OpTypeImage`
    pub const TYPE_IMAGE: u16 = 25;
    /// `OpTypeSampledImage`
    pub const TYPE_SAMPLED_IMAGE: u16 = 27;
    /// `OpTypeArray`
    pub const TYPE_ARRAY: u16 = 28;
    /// `OpTypeRuntimeArray`
    pub const TYPE_RUNTIME_ARRAY: u16 = 29;
    /// `OpTypeStruct`
    pub const TYPE_STRUCT: u16 = 30;
    /// `OpTypePointer`
    pub const TYPE_POINTER: u16 = 32;
    /// `OpTypeFunction`
    pub const TYPE_FUNCTION: u16 = 33;
    /// `OpConstantTrue`
    pub const CONSTANT_TRUE: u16 = 41;
    /// `OpConstantFalse`
    pub const CONSTANT_FALSE: u16 = 42;
    /// `OpConstant`
    pub const CONSTANT: u16 = 43;
    /// `OpConstantComposite`
    pub const CONSTANT_COMPOSITE: u16 = 44;
    /// `OpFunction`
    pub const FUNCTION: u16 = 54;
    /// `OpFunctionEnd`
    pub const FUNCTION_END: u16 = 56;
    /// `OpVariable`
    pub const VARIABLE: u16 = 59;
    /// `OpLoad`
    pub const LOAD: u16 = 61;
    /// `OpStore`
    pub const STORE: u16 = 62;
    /// `OpAccessChain`
    pub const ACCESS_CHAIN: u16 = 65;
    /// `OpDecorate`
    pub const DECORATE: u16 = 71;
    /// `OpMemberDecorate`
    pub const MEMBER_DECORATE: u16 = 72;
    /// `OpVectorShuffle`
    pub const VECTOR_SHUFFLE: u16 = 79;
    /// `OpCompositeConstruct`
    pub const COMPOSITE_CONSTRUCT: u16 = 80;
    /// `OpCompositeExtract`
    pub const COMPOSITE_EXTRACT: u16 = 81;
    /// `OpImageSampleImplicitLod`
    pub const IMAGE_SAMPLE_IMPLICIT_LOD: u16 = 87;
    /// `OpImageFetch`
    pub const IMAGE_FETCH: u16 = 95;
    /// `OpImageWrite`
    pub const IMAGE_WRITE: u16 = 99;
    /// `OpConvertFToU`
    pub const CONVERT_F_TO_U: u16 = 109;
    /// `OpConvertFToS`
    pub const CONVERT_F_TO_S: u16 = 110;
    /// `OpConvertSToF`
    pub const CONVERT_S_TO_F: u16 = 111;
    /// `OpConvertUToF`
    pub const CONVERT_U_TO_F: u16 = 112;
    /// `OpBitcast`
    pub const BITCAST: u16 = 124;
    /// `OpSNegate`
    pub const S_NEGATE: u16 = 126;
    /// `OpFNegate`
    pub const F_NEGATE: u16 = 127;
    /// `OpIAdd`
    pub const I_ADD: u16 = 128;
    /// `OpFAdd`
    pub const F_ADD: u16 = 129;
    /// `OpISub`
    pub const I_SUB: u16 = 130;
    /// `OpFSub`
    pub const F_SUB: u16 = 131;
    /// `OpIMul`
    pub const I_MUL: u16 = 132;
    /// `OpFMul`
    pub const F_MUL: u16 = 133;
    /// `OpUDiv`
    pub const U_DIV: u16 = 134;
    /// `OpFDiv`
    pub const F_DIV: u16 = 136;
    /// `OpVectorTimesScalar`
    pub const VECTOR_TIMES_SCALAR: u16 = 142;
    /// `OpDot`
    pub const DOT: u16 = 148;
    /// `OpIsNan`
    pub const IS_NAN: u16 = 156;
    /// `OpLogicalOr`
    pub const LOGICAL_OR: u16 = 166;
    /// `OpLogicalAnd`
    pub const LOGICAL_AND: u16 = 167;
    /// `OpLogicalNot`
    pub const LOGICAL_NOT: u16 = 168;
    /// `OpSelect`
    pub const SELECT: u16 = 169;
    /// `OpIEqual`
    pub const I_EQUAL: u16 = 170;
    /// `OpINotEqual`
    pub const I_NOT_EQUAL: u16 = 171;
    /// `OpUGreaterThan`
    pub const U_GREATER_THAN: u16 = 172;
    /// `OpSGreaterThan`
    pub const S_GREATER_THAN: u16 = 173;
    /// `OpUGreaterThanEqual`
    pub const U_GREATER_THAN_EQUAL: u16 = 174;
    /// `OpSGreaterThanEqual`
    pub const S_GREATER_THAN_EQUAL: u16 = 175;
    /// `OpULessThan`
    pub const U_LESS_THAN: u16 = 176;
    /// `OpSLessThan`
    pub const S_LESS_THAN: u16 = 177;
    /// `OpULessThanEqual`
    pub const U_LESS_THAN_EQUAL: u16 = 178;
    /// `OpSLessThanEqual`
    pub const S_LESS_THAN_EQUAL: u16 = 179;
    /// `OpFOrdEqual`
    pub const F_ORD_EQUAL: u16 = 180;
    /// `OpFOrdNotEqual`
    pub const F_ORD_NOT_EQUAL: u16 = 182;
    /// `OpFOrdLessThan`
    pub const F_ORD_LESS_THAN: u16 = 184;
    /// `OpFOrdGreaterThan`
    pub const F_ORD_GREATER_THAN: u16 = 186;
    /// `OpFOrdLessThanEqual`
    pub const F_ORD_LESS_THAN_EQUAL: u16 = 188;
    /// `OpFOrdGreaterThanEqual`
    pub const F_ORD_GREATER_THAN_EQUAL: u16 = 190;
    /// `OpShiftRightLogical`
    pub const SHIFT_RIGHT_LOGICAL: u16 = 194;
    /// `OpShiftRightArithmetic`
    pub const SHIFT_RIGHT_ARITHMETIC: u16 = 195;
    /// `OpShiftLeftLogical`
    pub const SHIFT_LEFT_LOGICAL: u16 = 196;
    /// `OpBitwiseOr`
    pub const BITWISE_OR: u16 = 197;
    /// `OpBitwiseXor`
    pub const BITWISE_XOR: u16 = 198;
    /// `OpBitwiseAnd`
    pub const BITWISE_AND: u16 = 199;
    /// `OpLoopMerge`
    pub const LOOP_MERGE: u16 = 246;
    /// `OpSelectionMerge`
    pub const SELECTION_MERGE: u16 = 247;
    /// `OpLabel`
    pub const LABEL: u16 = 248;
    /// `OpBranch`
    pub const BRANCH: u16 = 249;
    /// `OpBranchConditional`
    pub const BRANCH_CONDITIONAL: u16 = 250;
    /// `OpKill`
    pub const KILL: u16 = 252;
    /// `OpReturn`
    pub const RETURN: u16 = 253;
}

/// SPIR-V enumerations (capabilities, storage classes, decorations, built-ins).
#[allow(dead_code)]
pub mod enums {
    /// Capability `Shader` (`1`).
    pub const CAP_SHADER: u32 = 1;
    /// Capability `ClipDistance` (`32`).
    pub const CAP_CLIP_DISTANCE: u32 = 32;
    /// AddressingModel `Logical` (`0`).
    pub const ADDR_LOGICAL: u32 = 0;
    /// MemoryModel `GLSL450` (`1`).
    pub const MEM_GLSL450: u32 = 1;

    /// ExecutionModel `Vertex` (`0`).
    pub const EXEC_VERTEX: u32 = 0;
    /// ExecutionModel `Fragment` (`4`).
    pub const EXEC_FRAGMENT: u32 = 4;
    /// ExecutionModel `GLCompute` (`5`).
    pub const EXEC_GL_COMPUTE: u32 = 5;

    /// ExecutionMode `OriginUpperLeft` (`7`).
    pub const MODE_ORIGIN_UPPER_LEFT: u32 = 7;
    /// ExecutionMode `EarlyFragmentTests` (`9`).
    pub const MODE_EARLY_FRAGMENT_TESTS: u32 = 9;
    /// ExecutionMode `DepthReplacing` (`12`).
    pub const MODE_DEPTH_REPLACING: u32 = 12;
    /// ExecutionMode `LocalSize` (`17`).
    pub const MODE_LOCAL_SIZE: u32 = 17;

    /// StorageClass `UniformConstant` (`0`).
    pub const SC_UNIFORM_CONSTANT: u32 = 0;
    /// StorageClass `Input` (`1`).
    pub const SC_INPUT: u32 = 1;
    /// StorageClass `Uniform` (`2`).
    pub const SC_UNIFORM: u32 = 2;
    /// StorageClass `Output` (`3`).
    pub const SC_OUTPUT: u32 = 3;
    /// StorageClass `Function` (`7`).
    pub const SC_FUNCTION: u32 = 7;
    /// StorageClass `PushConstant` (`9`).
    pub const SC_PUSH_CONSTANT: u32 = 9;
    /// StorageClass `StorageBuffer` (`12`).
    pub const SC_STORAGE_BUFFER: u32 = 12;

    /// Decoration `Block` (`2`).
    pub const DEC_BLOCK: u32 = 2;
    /// Decoration `ArrayStride` (`6`).
    pub const DEC_ARRAY_STRIDE: u32 = 6;
    /// Decoration `BuiltIn` (`11`).
    pub const DEC_BUILT_IN: u32 = 11;
    /// Decoration `Flat` (`14`).
    pub const DEC_FLAT: u32 = 14;
    /// Decoration `NonWritable` (`24`).
    pub const DEC_NON_WRITABLE: u32 = 24;
    /// Decoration `NonReadable` (`25`).
    pub const DEC_NON_READABLE: u32 = 25;
    /// ImageFormat `Rgba8` (`4`).
    pub const IMG_FMT_RGBA8: u32 = 4;
    /// ImageOperands `Lod` (`0x2`).
    pub const IMG_OP_LOD: u32 = 0x2;
    /// Decoration `Location` (`30`).
    pub const DEC_LOCATION: u32 = 30;
    /// Decoration `Index` (`32`, for dual-source blending).
    pub const DEC_INDEX: u32 = 32;
    /// Decoration `Binding` (`33`).
    pub const DEC_BINDING: u32 = 33;
    /// Decoration `DescriptorSet` (`34`).
    pub const DEC_DESCRIPTOR_SET: u32 = 34;
    /// Decoration `Offset` (`35`).
    pub const DEC_OFFSET: u32 = 35;

    /// BuiltIn `Position` (`0`).
    pub const BUILTIN_POSITION: u32 = 0;
    /// BuiltIn `ClipDistance` (`3`).
    pub const BUILTIN_CLIP_DISTANCE: u32 = 3;
    /// BuiltIn `FragCoord` (`15`).
    pub const BUILTIN_FRAG_COORD: u32 = 15;
    /// BuiltIn `FragDepth` (`22`).
    pub const BUILTIN_FRAG_DEPTH: u32 = 22;
    /// BuiltIn `GlobalInvocationId` (`28`).
    pub const BUILTIN_GLOBAL_INVOCATION_ID: u32 = 28;
    /// BuiltIn `VertexIndex` (`42`).
    pub const BUILTIN_VERTEX_INDEX: u32 = 42;

    /// GLSL.std.450 `FAbs` (`4`).
    pub const GLSL_FABS: u32 = 4;
    /// GLSL.std.450 `Floor` (`8`).
    pub const GLSL_FLOOR: u32 = 8;
    /// GLSL.std.450 `Pow` (`26`).
    pub const GLSL_POW: u32 = 26;
    /// GLSL.std.450 `Exp2` (`29`).
    pub const GLSL_EXP2: u32 = 29;
    /// GLSL.std.450 `Sqrt` (`31`).
    pub const GLSL_SQRT: u32 = 31;
    /// GLSL.std.450 `InverseSqrt` (`32`).
    pub const GLSL_INVERSE_SQRT: u32 = 32;
    /// GLSL.std.450 `FMin` (`37`).
    pub const GLSL_FMIN: u32 = 37;
    /// GLSL.std.450 `UMin` (`38`).
    pub const GLSL_UMIN: u32 = 38;
    /// GLSL.std.450 `FMax` (`40`).
    pub const GLSL_FMAX: u32 = 40;
    /// GLSL.std.450 `FClamp` (`43`).
    pub const GLSL_FCLAMP: u32 = 43;
    /// GLSL.std.450 `UClamp` (`44`).
    pub const GLSL_UCLAMP: u32 = 44;
    /// GLSL.std.450 `SClamp` (`45`).
    pub const GLSL_SCLAMP: u32 = 45;
    /// GLSL.std.450 `FMix` (`46`).
    pub const GLSL_FMIX: u32 = 46;
}

/// Safe pure-Rust SPIR-V 1.3 binary module builder.
#[derive(Clone, Debug)]
pub struct SpvBuilder {
    next_id: u32,
    capabilities: Vec<u32>,
    ext_imports: Vec<u32>,
    memory_model: Vec<u32>,
    entry_points: Vec<u32>,
    exec_modes: Vec<u32>,
    annotations: Vec<u32>,
    types_globals: Vec<u32>,
    fn_header: Vec<u32>,
    fn_vars: Vec<u32>,
    fn_body: Vec<u32>,
    glsl_ext_id: Option<u32>,
    const_u32: HashMap<u32, u32>,
    const_i32: HashMap<i32, u32>,
    const_f32: HashMap<u32, u32>,
    ptr_cache: HashMap<(u32, u32), u32>,
    vec_cache: HashMap<(u32, u32), u32>,
    arr_cache: HashMap<(u32, u32), u32>,
    ty_void: Option<u32>,
    ty_bool: Option<u32>,
    ty_u32: Option<u32>,
    ty_i32: Option<u32>,
    ty_f32: Option<u32>,
    ty_image_2d_sampled: Option<u32>,
    ty_image_2d_storage_rgba8: Option<u32>,
    ty_sampled_image_2d: Option<u32>,
}

impl Default for SpvBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl SpvBuilder {
    /// Creates an empty SPIR-V 1.3 builder with `OpCapability Shader` and
    /// `OpMemoryModel Logical GLSL450` initialized.
    #[must_use]
    pub fn new() -> Self {
        let mut b = Self {
            next_id: 1,
            capabilities: Vec::new(),
            ext_imports: Vec::new(),
            memory_model: Vec::new(),
            entry_points: Vec::new(),
            exec_modes: Vec::new(),
            annotations: Vec::new(),
            types_globals: Vec::new(),
            fn_header: Vec::new(),
            fn_vars: Vec::new(),
            fn_body: Vec::new(),
            glsl_ext_id: None,
            const_u32: HashMap::new(),
            const_i32: HashMap::new(),
            const_f32: HashMap::new(),
            ptr_cache: HashMap::new(),
            vec_cache: HashMap::new(),
            arr_cache: HashMap::new(),
            ty_void: None,
            ty_bool: None,
            ty_u32: None,
            ty_i32: None,
            ty_f32: None,
            ty_image_2d_sampled: None,
            ty_image_2d_storage_rgba8: None,
            ty_sampled_image_2d: None,
        };
        push_inst(&mut b.capabilities, op::CAPABILITY, &[enums::CAP_SHADER]);
        push_inst(
            &mut b.memory_model,
            op::MEMORY_MODEL,
            &[enums::ADDR_LOGICAL, enums::MEM_GLSL450],
        );
        b
    }

    /// Declares an additional SPIR-V capability (e.g. `CAP_CLIP_DISTANCE`).
    pub fn capability(&mut self, cap: u32) {
        push_inst(&mut self.capabilities, op::CAPABILITY, &[cap]);
    }

    /// Allocates a fresh SPIR-V SSA ID.
    pub fn id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    /// Imports `"GLSL.std.450"` if not yet imported and returns its extension ID.
    pub fn glsl_ext(&mut self) -> u32 {
        if let Some(id) = self.glsl_ext_id {
            return id;
        }
        let id = self.id();
        let mut ops = vec![id];
        encode_string("GLSL.std.450", &mut ops);
        push_inst(&mut self.ext_imports, op::EXT_INST_IMPORT, &ops);
        self.glsl_ext_id = Some(id);
        id
    }

    /// Declares an `OpEntryPoint`.
    pub fn entry_point(&mut self, exec_model: u32, fn_id: u32, name: &str, interface: &[u32]) {
        let mut ops = vec![exec_model, fn_id];
        encode_string(name, &mut ops);
        ops.extend_from_slice(interface);
        push_inst(&mut self.entry_points, op::ENTRY_POINT, &ops);
    }

    /// Declares an `OpExecutionMode`.
    pub fn exec_mode(&mut self, fn_id: u32, mode: u32, extra: &[u32]) {
        let mut ops = vec![fn_id, mode];
        ops.extend_from_slice(extra);
        push_inst(&mut self.exec_modes, op::EXECUTION_MODE, &ops);
    }

    /// Emits `OpDecorate`.
    pub fn decorate(&mut self, target: u32, dec: u32, extra: &[u32]) {
        let mut ops = vec![target, dec];
        ops.extend_from_slice(extra);
        push_inst(&mut self.annotations, op::DECORATE, &ops);
    }

    /// Emits `OpMemberDecorate`.
    pub fn member_decorate(&mut self, struct_ty: u32, member: u32, dec: u32, extra: &[u32]) {
        let mut ops = vec![struct_ty, member, dec];
        ops.extend_from_slice(extra);
        push_inst(&mut self.annotations, op::MEMBER_DECORATE, &ops);
    }

    /// Returns (and caches) `OpTypeVoid`.
    pub fn ty_void(&mut self) -> u32 {
        if let Some(id) = self.ty_void {
            return id;
        }
        let id = self.id();
        push_inst(&mut self.types_globals, op::TYPE_VOID, &[id]);
        self.ty_void = Some(id);
        id
    }

    /// Returns (and caches) `OpTypeBool`.
    pub fn ty_bool(&mut self) -> u32 {
        if let Some(id) = self.ty_bool {
            return id;
        }
        let id = self.id();
        push_inst(&mut self.types_globals, op::TYPE_BOOL, &[id]);
        self.ty_bool = Some(id);
        id
    }

    /// Returns (and caches) unsigned 32-bit integer type.
    pub fn ty_u32(&mut self) -> u32 {
        if let Some(id) = self.ty_u32 {
            return id;
        }
        let id = self.id();
        push_inst(&mut self.types_globals, op::TYPE_INT, &[id, 32, 0]);
        self.ty_u32 = Some(id);
        id
    }

    /// Returns (and caches) signed 32-bit integer type.
    pub fn ty_i32(&mut self) -> u32 {
        if let Some(id) = self.ty_i32 {
            return id;
        }
        let id = self.id();
        push_inst(&mut self.types_globals, op::TYPE_INT, &[id, 32, 1]);
        self.ty_i32 = Some(id);
        id
    }

    /// Returns (and caches) 32-bit float type.
    pub fn ty_f32(&mut self) -> u32 {
        if let Some(id) = self.ty_f32 {
            return id;
        }
        let id = self.id();
        push_inst(&mut self.types_globals, op::TYPE_FLOAT, &[id, 32]);
        self.ty_f32 = Some(id);
        id
    }

    /// Returns (and caches) `OpTypeVector(elem_ty, count)`.
    pub fn ty_vec(&mut self, elem_ty: u32, count: u32) -> u32 {
        if let Some(&id) = self.vec_cache.get(&(elem_ty, count)) {
            return id;
        }
        let id = self.id();
        push_inst(&mut self.types_globals, op::TYPE_VECTOR, &[id, elem_ty, count]);
        self.vec_cache.insert((elem_ty, count), id);
        id
    }

    /// Returns `vec2<f32>`.
    pub fn ty_vec2(&mut self) -> u32 {
        let f = self.ty_f32();
        self.ty_vec(f, 2)
    }

    /// Returns `vec3<f32>`.
    pub fn ty_vec3(&mut self) -> u32 {
        let f = self.ty_f32();
        self.ty_vec(f, 3)
    }

    /// Returns `vec4<f32>`.
    pub fn ty_vec4(&mut self) -> u32 {
        let f = self.ty_f32();
        self.ty_vec(f, 4)
    }

    /// Returns `ivec2`.
    pub fn ty_ivec2(&mut self) -> u32 {
        let i = self.ty_i32();
        self.ty_vec(i, 2)
    }

    /// Returns `uvec3`.
    pub fn ty_uvec3(&mut self) -> u32 {
        let u = self.ty_u32();
        self.ty_vec(u, 3)
    }

    /// Returns `uvec4`.
    pub fn ty_uvec4(&mut self) -> u32 {
        let u = self.ty_u32();
        self.ty_vec(u, 4)
    }

    /// Returns (and caches) `OpTypeArray(elem_ty, const_u32(len))`.
    pub fn ty_array(&mut self, elem_ty: u32, len: u32) -> u32 {
        let len_id = self.const_u32(len);
        if let Some(&id) = self.arr_cache.get(&(elem_ty, len_id)) {
            return id;
        }
        let id = self.id();
        push_inst(&mut self.types_globals, op::TYPE_ARRAY, &[id, elem_ty, len_id]);
        self.arr_cache.insert((elem_ty, len_id), id);
        id
    }

    /// Creates an `OpTypeRuntimeArray(elem_ty)`.
    pub fn ty_runtime_array(&mut self, elem_ty: u32) -> u32 {
        let id = self.id();
        push_inst(&mut self.types_globals, op::TYPE_RUNTIME_ARRAY, &[id, elem_ty]);
        id
    }

    /// Creates an `OpTypeStruct(members...)`.
    pub fn ty_struct(&mut self, members: &[u32]) -> u32 {
        let id = self.id();
        let mut ops = vec![id];
        ops.extend_from_slice(members);
        push_inst(&mut self.types_globals, op::TYPE_STRUCT, &ops);
        id
    }

    /// Returns (and caches) a 2D sampled `OpTypeImage` (`texture2D`, `Sampled = 1`).
    pub fn ty_image_2d_sampled(&mut self) -> u32 {
        if let Some(id) = self.ty_image_2d_sampled {
            return id;
        }
        let f32_ty = self.ty_f32();
        let img_ty = self.id();
        // OpTypeImage: SampledType=f32, Dim=2D(1), Depth=0, Arrayed=0, MS=0, Sampled=1, Format=Unknown(0)
        push_inst(&mut self.types_globals, op::TYPE_IMAGE, &[img_ty, f32_ty, 1, 0, 0, 0, 1, 0]);
        self.ty_image_2d_sampled = Some(img_ty);
        img_ty
    }

    /// Returns (and caches) a 2D `rgba8` storage `OpTypeImage` (`image2D`, `Sampled = 2`).
    pub fn ty_image_2d_storage_rgba8(&mut self) -> u32 {
        if let Some(id) = self.ty_image_2d_storage_rgba8 {
            return id;
        }
        let f32_ty = self.ty_f32();
        let img_ty = self.id();
        // OpTypeImage: SampledType=f32, Dim=2D(1), Depth=0, Arrayed=0, MS=0, Sampled=2, Format=Rgba8(4)
        push_inst(
            &mut self.types_globals,
            op::TYPE_IMAGE,
            &[img_ty, f32_ty, 1, 0, 0, 0, 2, enums::IMG_FMT_RGBA8],
        );
        self.ty_image_2d_storage_rgba8 = Some(img_ty);
        img_ty
    }

    /// Returns (and caches) a 2D sampled image type (`sampler2D`).
    pub fn ty_sampled_image_2d(&mut self) -> u32 {
        if let Some(id) = self.ty_sampled_image_2d {
            return id;
        }
        let img_ty = self.ty_image_2d_sampled();
        let si_ty = self.id();
        push_inst(&mut self.types_globals, op::TYPE_SAMPLED_IMAGE, &[si_ty, img_ty]);
        self.ty_sampled_image_2d = Some(si_ty);
        si_ty
    }

    /// Returns (and caches) `OpTypePointer(storage_class, pointee_ty)`.
    pub fn ty_ptr(&mut self, storage_class: u32, pointee_ty: u32) -> u32 {
        if let Some(&id) = self.ptr_cache.get(&(storage_class, pointee_ty)) {
            return id;
        }
        let id = self.id();
        push_inst(&mut self.types_globals, op::TYPE_POINTER, &[id, storage_class, pointee_ty]);
        self.ptr_cache.insert((storage_class, pointee_ty), id);
        id
    }

    /// Creates an `OpTypeFunction(ret_ty, params...)`.
    pub fn ty_fn(&mut self, ret_ty: u32, params: &[u32]) -> u32 {
        let id = self.id();
        let mut ops = vec![id, ret_ty];
        ops.extend_from_slice(params);
        push_inst(&mut self.types_globals, op::TYPE_FUNCTION, &ops);
        id
    }

    /// Emits `OpConstantTrue` or `OpConstantFalse`.
    pub fn const_bool(&mut self, val: bool) -> u32 {
        let ty = self.ty_bool();
        let id = self.id();
        let opcode = if val { op::CONSTANT_TRUE } else { op::CONSTANT_FALSE };
        push_inst(&mut self.types_globals, opcode, &[ty, id]);
        id
    }

    /// Returns (and caches) an `OpConstant` of type `u32`.
    pub fn const_u32(&mut self, val: u32) -> u32 {
        if let Some(&id) = self.const_u32.get(&val) {
            return id;
        }
        let ty = self.ty_u32();
        let id = self.id();
        push_inst(&mut self.types_globals, op::CONSTANT, &[ty, id, val]);
        self.const_u32.insert(val, id);
        id
    }

    /// Returns (and caches) an `OpConstant` of type `i32`.
    pub fn const_i32(&mut self, val: i32) -> u32 {
        if let Some(&id) = self.const_i32.get(&val) {
            return id;
        }
        let ty = self.ty_i32();
        let id = self.id();
        push_inst(&mut self.types_globals, op::CONSTANT, &[ty, id, val as u32]);
        self.const_i32.insert(val, id);
        id
    }

    /// Returns (and caches) an `OpConstant` of type `f32`.
    pub fn const_f32(&mut self, val: f32) -> u32 {
        let bits = val.to_bits();
        if let Some(&id) = self.const_f32.get(&bits) {
            return id;
        }
        let ty = self.ty_f32();
        let id = self.id();
        push_inst(&mut self.types_globals, op::CONSTANT, &[ty, id, bits]);
        self.const_f32.insert(bits, id);
        id
    }

    /// Creates a composite constant (`vec2`/`vec3`/`vec4`).
    pub fn const_composite(&mut self, ty: u32, elems: &[u32]) -> u32 {
        let id = self.id();
        let mut ops = vec![ty, id];
        ops.extend_from_slice(elems);
        push_inst(&mut self.types_globals, op::CONSTANT_COMPOSITE, &ops);
        id
    }

    /// Declares a module-scope global `OpVariable`.
    pub fn global_var(&mut self, storage_class: u32, pointee_ty: u32) -> u32 {
        let ptr_ty = self.ty_ptr(storage_class, pointee_ty);
        let id = self.id();
        push_inst(&mut self.types_globals, op::VARIABLE, &[ptr_ty, id, storage_class]);
        id
    }

    /// Begins `void main()` and emits its entry label.
    pub fn begin_main(&mut self) -> u32 {
        let void_ty = self.ty_void();
        let fn_ty = self.ty_fn(void_ty, &[]);
        let fn_id = self.id();
        let entry_label = self.id();
        push_inst(&mut self.fn_header, op::FUNCTION, &[void_ty, fn_id, 0, fn_ty]);
        push_inst(&mut self.fn_header, op::LABEL, &[entry_label]);
        fn_id
    }

    /// Declares a function-scope local variable (automatically placed at the top of `main`'s entry block).
    pub fn local_var(&mut self, pointee_ty: u32) -> u32 {
        let ptr_ty = self.ty_ptr(enums::SC_FUNCTION, pointee_ty);
        let id = self.id();
        push_inst(&mut self.fn_vars, op::VARIABLE, &[ptr_ty, id, enums::SC_FUNCTION]);
        id
    }

    /// Appends a raw instruction to the active function body.
    pub fn emit(&mut self, opcode: u16, operands: &[u32]) {
        push_inst(&mut self.fn_body, opcode, operands);
    }

    /// Emits an instruction that produces a result ID: `Op(res_ty, res_id, args...)`.
    pub fn emit_res(&mut self, opcode: u16, res_ty: u32, args: &[u32]) -> u32 {
        let id = self.id();
        let mut ops = Vec::with_capacity(2 + args.len());
        ops.push(res_ty);
        ops.push(id);
        ops.extend_from_slice(args);
        push_inst(&mut self.fn_body, opcode, &ops);
        id
    }

    /// Emits a GLSL.std.450 extended instruction.
    pub fn glsl(&mut self, res_ty: u32, ext_op: u32, args: &[u32]) -> u32 {
        let ext = self.glsl_ext();
        let mut ops = Vec::with_capacity(2 + args.len());
        ops.push(ext);
        ops.push(ext_op);
        ops.extend_from_slice(args);
        self.emit_res(op::EXT_INST, res_ty, &ops)
    }

    /// Emits `OpLoad`.
    pub fn load(&mut self, ty: u32, ptr: u32) -> u32 {
        self.emit_res(op::LOAD, ty, &[ptr])
    }

    /// Emits `OpStore`.
    pub fn store(&mut self, ptr: u32, val: u32) {
        self.emit(op::STORE, &[ptr, val]);
    }

    /// Emits `OpAccessChain`.
    pub fn access_chain(&mut self, ptr_ty: u32, base: u32, indices: &[u32]) -> u32 {
        let mut ops = Vec::with_capacity(1 + indices.len());
        ops.push(base);
        ops.extend_from_slice(indices);
        self.emit_res(op::ACCESS_CHAIN, ptr_ty, &ops)
    }

    /// Emits `OpCompositeExtract` with a single literal index.
    pub fn extract(&mut self, elem_ty: u32, composite: u32, idx: u32) -> u32 {
        self.emit_res(op::COMPOSITE_EXTRACT, elem_ty, &[composite, idx])
    }

    /// Emits `OpCompositeConstruct`.
    pub fn construct(&mut self, res_ty: u32, elems: &[u32]) -> u32 {
        self.emit_res(op::COMPOSITE_CONSTRUCT, res_ty, elems)
    }

    /// Emits `OpVectorShuffle`.
    pub fn shuffle(&mut self, res_ty: u32, v1: u32, v2: u32, comps: &[u32]) -> u32 {
        let mut ops = Vec::with_capacity(2 + comps.len());
        ops.push(v1);
        ops.push(v2);
        ops.extend_from_slice(comps);
        self.emit_res(op::VECTOR_SHUFFLE, res_ty, &ops)
    }

    /// Emits `OpLabel`.
    pub fn label(&mut self, id: u32) {
        self.emit(op::LABEL, &[id]);
    }

    /// Emits `OpSelectionMerge %merge None` followed by `OpBranchConditional`.
    pub fn branch_if(&mut self, cond: u32, then_lbl: u32, else_lbl: u32, merge_lbl: u32) {
        self.emit(op::SELECTION_MERGE, &[merge_lbl, 0]);
        self.emit(op::BRANCH_CONDITIONAL, &[cond, then_lbl, else_lbl]);
    }

    /// Finishes `main()` with `OpReturn` + `OpFunctionEnd` and assembles the complete SPIR-V word stream.
    #[must_use]
    pub fn finish(mut self) -> Vec<u32> {
        self.emit(op::RETURN, &[]);
        self.emit(op::FUNCTION_END, &[]);

        let total_len = 5
            + self.capabilities.len()
            + self.ext_imports.len()
            + self.memory_model.len()
            + self.entry_points.len()
            + self.exec_modes.len()
            + self.annotations.len()
            + self.types_globals.len()
            + self.fn_header.len()
            + self.fn_vars.len()
            + self.fn_body.len();

        let mut words = Vec::with_capacity(total_len);
        words.push(SPIRV_MAGIC);
        words.push(SPIRV_VERSION_1_3);
        words.push(0); // Generator magic
        words.push(self.next_id);
        words.push(0); // Schema

        words.extend_from_slice(&self.capabilities);
        words.extend_from_slice(&self.ext_imports);
        words.extend_from_slice(&self.memory_model);
        words.extend_from_slice(&self.entry_points);
        words.extend_from_slice(&self.exec_modes);
        words.extend_from_slice(&self.annotations);
        words.extend_from_slice(&self.types_globals);
        words.extend_from_slice(&self.fn_header);
        words.extend_from_slice(&self.fn_vars);
        words.extend_from_slice(&self.fn_body);
        words
    }
}

#[inline]
fn push_inst(dst: &mut Vec<u32>, opcode: u16, operands: &[u32]) {
    let word_count = (1 + operands.len()) as u32;
    dst.push((word_count << 16) | u32::from(opcode));
    dst.extend_from_slice(operands);
}

fn encode_string(s: &str, out: &mut Vec<u32>) {
    let bytes = s.as_bytes();
    let total = bytes.len() + 1;
    let words = total.div_ceil(4);
    for w in 0..words {
        let mut word = 0u32;
        for b in 0..4 {
            let idx = w * 4 + b;
            let byte = if idx < bytes.len() { bytes[idx] } else { 0 };
            word |= u32::from(byte) << (b * 8);
        }
        out.push(word);
    }
}

/// Validates SPIR-V binary framing, header magic/version, ID bound, required
/// `OpCapability` / `OpMemoryModel` / `OpEntryPoint`, and balanced functions.
///
/// # Errors
/// Returns a descriptive error string when the SPIR-V stream is malformed.
pub fn validate_spirv_words(words: &[u32]) -> Result<(), String> {
    if words.len() < 5 {
        return Err("SPIR-V module shorter than 5-word header".into());
    }
    if words[0] != SPIRV_MAGIC {
        return Err(format!("invalid SPIR-V magic: 0x{:08X}", words[0]));
    }
    let version = words[1];
    if !(0x0001_0000..=0x0001_0600).contains(&version) {
        return Err(format!("unsupported SPIR-V version: 0x{version:08X}"));
    }
    let bound = words[3];
    if bound < 2 {
        return Err(format!("invalid SPIR-V ID bound: {bound}"));
    }

    let mut pos = 5usize;
    let mut has_cap = false;
    let mut has_mem_model = false;
    let mut has_entry = false;
    let mut in_fn = false;

    while pos < words.len() {
        let head = words[pos];
        let count = (head >> 16) as usize;
        let opcode = (head & 0xFFFF) as u16;
        if count == 0 || pos + count > words.len() {
            return Err(format!("truncated SPIR-V instruction at word {pos} (count={count})"));
        }
        match opcode {
            op::CAPABILITY => has_cap = true,
            op::MEMORY_MODEL => has_mem_model = true,
            op::ENTRY_POINT => has_entry = true,
            op::FUNCTION => {
                if in_fn {
                    return Err("nested OpFunction".into());
                }
                in_fn = true;
            }
            op::FUNCTION_END => {
                if !in_fn {
                    return Err("OpFunctionEnd outside function".into());
                }
                in_fn = false;
            }
            _ => {}
        }
        pos += count;
    }

    if !has_cap {
        return Err("missing OpCapability".into());
    }
    if !has_mem_model {
        return Err("missing OpMemoryModel".into());
    }
    if !has_entry {
        return Err("missing OpEntryPoint".into());
    }
    if in_fn {
        return Err("unterminated OpFunction".into());
    }
    Ok(())
}
