use gedk::prelude::*;

pub struct TomopyView {
    pub title: String,
    pub ngridx: usize,
    pub ngridy: usize,
    pub nangles: usize,
}

impl TomopyView {
    pub fn new(title: impl Into<String>, ngridx: usize, ngridy: usize, nangles: usize) -> Self {
        Self {
            title: title.into(),
            ngridx,
            ngridy,
            nangles,
        }
    }
}

impl Render for TomopyView {
    fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
        div().child(format!(
            "{} | {}x{} angles={}",
            self.title, self.ngridx, self.ngridy, self.nangles
        ))
    }
}
