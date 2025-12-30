{
  description = "A devShell example";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    flake-utils.url = "github:numtide/flake-utils";
    fenix = {
      url = "github:nix-community/fenix";
      inputs.nixpkgs.follows = "nixpkgs";
    };
    naersk.url = "github:nix-community/naersk";
  };

  outputs =
    {
      self,
      flake-utils,
      fenix,
      naersk,
      nixpkgs,
    }:
    flake-utils.lib.eachDefaultSystem (
      system:
      let
        pkgs = import nixpkgs {
          inherit system;
          overlays = [ fenix.overlays.default ];
          config.allowUnfree = true;
        };

        toolchain = pkgs.fenix.complete.withComponents [
          "cargo"
          "clippy"
          "rust-src"
          "rustc"
          "rustfmt"
        ];

        naersk-build = pkgs.callPackage naersk {
          cargo = toolchain;
          rustc = toolchain;
        };
      in
      {
        packages.default = naersk-build.buildPackage {
          src = ./.;
        };

        devShells.default = pkgs.mkShell {
          name = "zed-rust-shell";

          packages = [
            pkgs.zed-editor-fhs
            toolchain
            pkgs.cudaPackages.cudatoolkit
            pkgs.cudaPackages.cuda_nvrtc
          ];

          shellHook = ''
            export LD_LIBRARY_PATH="/run/opengl-driver/lib:${
              pkgs.lib.makeLibraryPath [
                pkgs.cudaPackages.cudatoolkit
                pkgs.cudaPackages.cuda_nvrtc
                pkgs.stdenv.cc.cc.lib # 很多时候也需要 libstdc++.so.6
              ]
            }:$LD_LIBRARY_PATH"

            # 可选：如果你在使用一些需要 CUDA_PATH 的工具
            export CUDA_PATH=${pkgs.cudaPackages.cudatoolkit}
          '';
        };
      }
    );
}
