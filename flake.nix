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
      rec {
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
            export LD_LIBRARY_PATH=${pkgs.cudaPackages.cudatoolkit}/lib:${pkgs.cudaPackages.cuda_nvrtc}/lib:$LD_LIBRARY_PATH
          '';
        };
      }
    );
}
