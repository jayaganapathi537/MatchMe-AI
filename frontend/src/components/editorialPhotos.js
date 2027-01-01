// Public editorial stock imagery only. Never used as model inputs or inventory.
// Pexels licence: https://www.pexels.com/license/
const photo = (id, author, source, alt, position = '50% 35%') => ({
  src: `https://images.pexels.com/photos/${id}/pexels-photo-${id}.jpeg?auto=compress&cs=tinysrgb&w=1200`,
  author, source, alt, position,
});
export const EDITORIAL_PHOTOS = {
  hero: photo(9167117, 'Darina Belonogova', 'https://www.pexels.com/photo/group-of-women-in-neutral-colored-clothing-posing-in-studio-on-white-background-9167117/', 'Three women wearing coordinated cream, beige and brown clothing in a studio', '50% 28%'),
  profile: photo(6774289, 'Michelle Leman', 'https://www.pexels.com/photo/serious-stylish-diverse-women-in-studio-6774289/', 'Two women in coordinated clothing facing each other in a studio', '50% 25%'),
  wardrobe: photo(9594683, 'Ron Lach', 'https://www.pexels.com/photo/fashion-woman-standing-shopping-9594683/', 'A woman considering a rail of softly coloured clothing', '50% 42%'),
  coordination: photo(7691223, 'Monstera Production', 'https://www.pexels.com/photo/multiracial-women-in-elegant-formal-outfits-7691223/', 'Coordinating green, blue and pink tailored jackets', '50% 42%'),
  portrait: photo(6774332, 'Michelle Leman', 'https://www.pexels.com/photo/smiling-diverse-women-in-trendy-outfits-and-with-makeup-6774332/', 'Two women in complementary pastel knitwear', '50% 22%'),
  studio: photo(31649566, 'magapls', 'https://www.pexels.com/photo/elegant-fashion-portrait-of-two-women-in-beige-dresses-31649566/', 'Two women styled in complementary beige dresses', '50% 30%'),
};
