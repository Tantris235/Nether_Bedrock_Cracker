use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=src/cuda_kernels.cu");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    if env::var_os("CARGO_FEATURE_CUDA").is_none() {
        return;
    }

    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR is set by Cargo"));
    let cuda_path = env::var_os("CUDA_PATH")
        .or_else(|| env::var_os("CUDA_HOME"))
        .map(PathBuf::from)
        .or_else(|| {
            let default = PathBuf::from(if cfg!(windows) {
                r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6"
            } else {
                "/usr/local/cuda"
            });
            default.exists().then_some(default)
        });
    let nvcc = cuda_path
        .as_ref()
        .map(|path| {
            path.join("bin")
                .join(if cfg!(windows) { "nvcc.exe" } else { "nvcc" })
        })
        .filter(|path| path.exists())
        .unwrap_or_else(|| PathBuf::from("nvcc"));
    let library = out_dir.join(if cfg!(windows) {
        "bedrock_cuda.lib"
    } else {
        "libbedrock_cuda.a"
    });

    let mut command = Command::new(nvcc);
    command
        .args(["--lib", "-std=c++17", "-arch=sm_89"])
        .arg("src/cuda_kernels.cu")
        .arg("-o")
        .arg(&library);
    if !cfg!(windows) {
        command.arg("-Xcompiler=-fPIC");
    } else {
        command.arg("-Xcompiler=/MT");
    }

    let status = command.status().expect("failed to execute nvcc");
    assert!(status.success(), "nvcc failed to compile CUDA kernels");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=bedrock_cuda");

    if let Some(cuda_path) = cuda_path {
        let library_dir = if cfg!(windows) {
            cuda_path.join("lib").join("x64")
        } else {
            cuda_path.join("lib64")
        };
        println!("cargo:rustc-link-search=native={}", library_dir.display());
    }
    println!("cargo:rustc-link-lib=static=cudart_static");
    if cfg!(windows) {
        for library in ["advapi32", "ole32", "shell32", "user32", "ws2_32"] {
            println!("cargo:rustc-link-lib={library}");
        }
    } else {
        for library in ["dl", "pthread", "rt", "stdc++"] {
            println!("cargo:rustc-link-lib={library}");
        }
    }
}
