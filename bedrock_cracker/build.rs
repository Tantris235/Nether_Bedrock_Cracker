use std::env;
#[cfg(windows)]
use std::fs;
use std::path::PathBuf;
use std::process::Command;

#[cfg(windows)]
fn configure_msvc(command: &mut Command, out_dir: &PathBuf) {
    let vswhere = PathBuf::from(
        env::var_os("ProgramFiles(x86)").expect("ProgramFiles(x86) is set on Windows"),
    )
    .join("Microsoft Visual Studio")
    .join("Installer")
    .join("vswhere.exe");
    let installation = Command::new(vswhere)
        .args([
            "-latest",
            "-products",
            "*",
            "-requires",
            "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
            "-property",
            "installationPath",
        ])
        .output()
        .expect("failed to execute Visual Studio vswhere");
    assert!(
        installation.status.success(),
        "vswhere failed to locate Visual Studio"
    );
    let installation = String::from_utf8(installation.stdout)
        .expect("vswhere returned a non-UTF-8 installation path");
    let devcmd = PathBuf::from(installation.trim())
        .join("Common7")
        .join("Tools")
        .join("VsDevCmd.bat");
    let initialize = out_dir.join("initialize-msvc-environment.cmd");
    fs::write(
        &initialize,
        format!(
            "@echo off\r\ncall \"{}\" -host_arch=x64 -arch=x64\r\nif errorlevel 1 exit /b %errorlevel%\r\nset\r\n",
            devcmd.display()
        ),
    )
    .expect("failed to write the Visual Studio environment script");
    let environment = Command::new("cmd.exe")
        .args(["/d", "/c"])
        .arg(initialize)
        .output()
        .expect("failed to initialize the Visual Studio build environment");
    let stdout = String::from_utf8_lossy(&environment.stdout);
    let stderr = String::from_utf8_lossy(&environment.stderr);
    assert!(
        environment.status.success(),
        "VsDevCmd.bat failed to initialize the Visual Studio build environment\nstdout: {stdout}\nstderr: {stderr}"
    );
    let variables = stdout.lines().filter_map(|line| {
        let (key, value) = line.split_once('=')?;
        (!key.is_empty() && !key.contains('=')).then_some((key, value))
    });
    command.envs(variables);
}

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
        #[cfg(windows)]
        configure_msvc(&mut command, &out_dir);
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
