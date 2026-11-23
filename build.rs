fn main() {
    // The CUDA backend (PTX generation via nvcc) was removed along with
    // src/cuda and kernel/ — see git history if it needs to be revived.
    println!("cargo:rerun-if-changed=build.rs");
}
